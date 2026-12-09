import torch
from torch import nn
from einops.layers.torch import Rearrange
from torch import Tensor
from typing import Dict, List, Optional

import torch.nn.functional as F
from lam.modules.blocks import patchify, unpatchify, SpatioTemporalTransformer, SpatioTransformer, SpatioBlock, SpatioTemporalBlock
from torch import Tensor
from torchvision import transforms
from lam.st import Transformer
from einops import rearrange, reduce, repeat
from transformers import T5EncoderModel, T5Tokenizer
from lam.genie.modules.blocks import VectorQuantizer                                                    
from vector_quantize_pytorch import VectorQuantize, ResidualVQ
from lam.lightning.lam import ActVAETraining
from lam.tactile import (ALL_BEND_CELLS, ALL_PRESSURE_CELLS, CONTACT_THRESHOLD, TactileDecoder, TactileEncoder,
                         canonical_cells, cells_to_maps, f1_score, zero_init)


IMAGENET_DEFAULT_MEAN = (0.485, 0.456, 0.406)
IMAGENET_DEFAULT_STD = (0.229, 0.224, 0.225)


def reconstruction_loss(feature_extractor, logits, x, features, change_threshold=None, change_pool=None):
    """Loss de reconstruction des frames 1..T-1 et vidéo reconstruite, plus des métriques à logger.

    change_threshold=None : la loss de l'extracteur sur toute l'image (comportement d'origine).
    Sinon (extracteur Identity uniquement) : la MSE des seuls patchs dont la différence absolue moyenne entre t et t+1
    dépasse change_threshold ; la MSE sur toute l'image est gardée dans les métriques (recon_loss_full), avec la
    fraction de patchs qui changent (change_frac). change_pool : voir compute_patch_loss (loss par fenêtre de patchs).
    """
    recon_loss, recon_video = feature_extractor.compute_loss(logits, x[:, 1:], features[:, 1:])
    if change_threshold is None:
        return recon_loss, recon_video, {}
    assert hasattr(feature_extractor, 'compute_patch_loss'), "recon_change_threshold demande l'extracteur Identity"
    patch_loss, change_mask = feature_extractor.compute_patch_loss(x[:, 1:], x[:, :-1], recon_video, change_threshold, change_pool)
    return patch_loss, recon_video, dict(recon_loss_full=recon_loss.detach(), change_frac=change_mask.float().mean())


class SigLIPContrastiveLoss(nn.Module): 
    def __init__(self, init_temperature: float = 0.07, init_bias: float = -10.0):
        super().__init__()
        self.log_temperature = nn.Parameter(torch.tensor(init_temperature).log())
        self.bias = nn.Parameter(torch.tensor(init_bias))
 
    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temperature.exp().clamp(min=1e-4)
 
    def forward(
        self,
        z_visual: torch.Tensor,  # (N, D)
        z_action: torch.Tensor,  # (N, D)
    ) -> torch.Tensor:
        N = z_visual.size(0)
        z_v = F.normalize(z_visual, dim=-1)
        z_a = F.normalize(z_action, dim=-1)
 
        # Matrice de similarité (N, N)
        sim = torch.matmul(z_v, z_a.t()) / self.temperature + self.bias
 
        # Labels : 1 sur la diagonale (paires positives), 0 ailleurs
        labels = torch.eye(N, device=z_visual.device)
 
        # BCE indépendante sur chaque paire (formulation SigLIP)
        return F.binary_cross_entropy_with_logits(sim, labels)
    

class InverseDynamicEncoder(nn.Module):
    def __init__(self,
                 model_dim: int,
                 n_layers: int,
                 n_heads: int,
                 act_latent_dim: int,
                 env_latent_dim: int,
                 dropout: float):
        
        super().__init__()
        self.readout_token = nn.Parameter(torch.randn(1, 1, 1, model_dim))
        nn.init.normal(self.readout_token, std=1e-6)

        self.layers = nn.ModuleList([
            SpatioTemporalBlock(model_dim, n_heads, dropout) for _ in range(n_layers)
        ])

        self.norm = nn.LayerNorm(model_dim)
        self.proj_action = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Linear(model_dim, act_latent_dim)
        )
        self.proj_env = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Linear(model_dim, env_latent_dim)
        ) 

    def forward(self, f_t: torch.Tensor, f_t_H: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B,P,D = f_t.shape
        x = torch.stack([f_t, f_t_H], dim=1)
        readout = repeat(self.readout_token, '1 1 1 d -> b t 1 d', b=B, t=2)
        x = torch.cat([readout, x], dim=2)
        for layer in self.layers:
            x = layer(x)
        
        x = self.norm(x)
        readout_out = x[:, -1, 0, :]
        zv_a = self.proj_action(readout_out)
        zv_e = self.proj_env(readout_out)
        return zv_a, zv_e

class ForwardDynamicsDecoder(nn.Module):
    def __init__(self,
                 model_dim: int,
                 n_layers: int,
                 n_heads: int,
                 act_latent_dim: int,
                 env_latent_dim: int,
                 dropout: float):
        
        super().__init__()
        self.act_proj = nn.Linear(act_latent_dim, model_dim)
        self.env_proj = nn.Linear(env_latent_dim, model_dim)

        self.layers = nn.ModuleList([
            SpatioBlock(model_dim, n_heads, dropout) for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(model_dim)

    def forward(self, f_t: torch.Tensor, z_qa: torch.Tensor, z_qi: torch.Tensor):
        B,P,D = f_t.shape

        act_cond = self.act_proj(z_qa).unsqueeze(1).expand(B, P,D)
        env_cond = self.env_proj(z_qi).unsqueeze(1).expand(B, P,D)

        x = (f_t + act_cond + env_cond).unsqueeze(1)

        for layer in self.layers:
            x = layer(x)

        x = self.norm(x)
        return x.squeeze(1)

class VDVAE(nn.Module):
    def __init__(self,
                 dino_repo,
                 dino_weights,
                 act_vae_checkpoint,
                 act_vae_cfg,
                 num_latents,
                 model_dim,
                 latent_dim,
                 act_latent_dim,
                 env_codebook_size,
                 env_latent_dim,
                 nhead,
                 enc_layers,
                 dec_layers,
                 lambda_rec,
                 lambda_vq,
                 lambda_con,
                 lambda_reg,
                 commitment_weight):
        
        super().__init__()
        act_vae_model = ActVAE(**act_vae_cfg)
        ckpt = ActVAETraining.load_from_checkpoint(act_vae_checkpoint, model=act_vae_model)
        self.act_vae = ckpt.model
        self.num_latents = num_latents
        self.model_dim = model_dim  
        self.latent_dim = latent_dim
        self.nhead = nhead
        self.enc_layers = enc_layers
        self.dec_layers = dec_layers
        self.act_latent_dim = act_latent_dim

        self.inv_encoder = InverseDynamicEncoder(
            model_dim=model_dim,
            n_layers=enc_layers,
            n_heads=nhead,
            act_latent_dim=act_latent_dim,
            env_latent_dim=env_latent_dim,
            dropout=0.1
        )

        self.fwd_decoder = ForwardDynamicsDecoder(
            model_dim=model_dim,
            n_layers=dec_layers,
            n_heads=nhead,
            act_latent_dim=act_latent_dim,
            env_latent_dim=env_latent_dim,
            dropout=0.1
        )

        self.feature_extractor = torch.hub.load(dino_repo, 'dinov3_vitb16', source='local', weights=dino_weights)
        self.feature_extractor.eval().to('cuda')

        for param in self.feature_extractor.parameters():
            param.requires_grad = False


        for param in self.act_vae.parameters():
            param.requires_grad = False
        self.act_vae.eval()

        self.act_codebook : nn.Embedding = self.act_vae.vq.codebook

        assert self.act_latent_dim == self.act_codebook.embedding_dim, "The latent dimension of the action VAE must match the embedding dimension of its codebook."

        self.env_vq = VectorQuantize(
            dim=env_latent_dim,
            codebook_size=env_codebook_size,
            commitment_weight=commitment_weight,
            use_cosine_sim=False

        )

        ## Get dino dim with dummy input
        dummy_input = torch.randn(1,3,224,392).to('cuda')
        with torch.no_grad():
            dummy_features = self.feature_extractor.forward_features(dummy_input)["x_norm_patchtokens"]

        self.feature_proj = nn.Linear(dummy_features.shape[-1], model_dim)


        ## Disentanglement head
        self.proj_action = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Linear(model_dim, act_latent_dim)
        )

        self.proj_env = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Linear(model_dim, env_latent_dim)
        )

        self.contrastive_loss = SigLIPContrastiveLoss()


        self.lambda_rec = lambda_rec
        self.lambda_vq = lambda_vq
        self.lambda_con = lambda_con
        self.lambda_reg = lambda_reg
        self.commitment_weight = commitment_weight


    def extract_features(self, x):
        if x.dim()==5:
            B,T,C,H,W = x.shape
            flat = rearrange(x, 'b t c h w -> (b t) c h w')
            tokens = self.feature_extractor.forward_features(flat)["x_norm_patchtokens"]
            return rearrange(tokens, '(b t) p f -> b t p f', b=B, t=T)
        elif x.dim() == 4:
            return self.feature_extractor.forward_features(x)["x_norm_patchtokens"]
    
    # def encode(self, x, registers=None, attention_mask=None):
    #     return self.encoder(x, registers=registers, attention_mask=attention_mask)
    
    def encode_actions(self, actions: torch.Tensor):
        if actions.dim() == 3:
            actions = actions.unsqueeze(1)
        
        B, T, P, C = actions.shape
        actions_flat = rearrange(actions, 'b t p c -> b t (p c)')

        with torch.no_grad():
            z_enc = self.act_vae.encode(actions_flat)
            z_lat = self.act_vae.to_latent(z_enc)
            z_a = z_lat.mean(dim=1)
        return z_a
    
    
    def _vq_losses(
        self,
        z_pre: torch.Tensor,
        z_e: torch.Tensor,
    ) -> torch.Tensor:
        """
        Loss VQ = commitment loss + codebook loss.
        Le codebook ActVAE est gelé → on calcule seulement la commitment loss
        pour z_{v,a} (pousser l'encodeur vers le codebook).
        Pour le codebook d'env (learnable), on calcule les deux.
        """
        commit = F.mse_loss(z_pre, z_e.detach())
        codebook = F.mse_loss(z_e, z_pre.detach())
        return commit + self.commitment_weight * codebook
 
    
    # def decode(self, x, actions=None, registers=None, attention_mask=None):
    #     return self.decoder(x, actions=actions, registers=registers, attention_mask=attention_mask)    
    
    def quantize_on_frozen_codebook(self, z_va, codebook):
        dist = torch.cdist(z_va, codebook.weight)
        indices = dist.argmin(dim=-1)
        z_e = codebook(indices)
        z_q = z_va + (z_e - z_va).detach()
        return z_q, z_e, indices
    
    def forward(self, frame_t: torch.Tensor, frame_t_H: torch.Tensor, actions: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:

        feats_t = self.extract_features(frame_t)
        feats_t_H = self.extract_features(frame_t_H)

        feats_t_proj = self.feature_proj(feats_t)
        feats_t_H_proj = self.feature_proj(feats_t_H)
        N, P, D = feats_t_proj.shape
        
        z_va, z_vi = self.inv_encoder(feats_t_proj, feats_t_H_proj)

        z_qa, z_ea, act_indices = self.quantize_on_frozen_codebook(z_va, self.act_codebook)

        z_qi, env_indices, env_commit_loss = self.env_vq(z_vi)

        ft_H_hat = self.fwd_decoder(feats_t_proj, z_qa, z_qi)


        if actions is not None:
            z_a = self.encode_actions(actions)
        else:
            z_a = z_qa.detach()

        loss_contrastive = self.contrastive_loss(z_va, z_a)
        loss_recon = F.mse_loss(ft_H_hat, feats_t_H_proj)
        loss_vq_act = F.mse_loss(z_va, z_ea.detach())
        loss_vq_env = env_commit_loss
        loss_reg = z_vi.abs().mean()
        L_total = self.lambda_rec * loss_recon + self.lambda_vq * (loss_vq_act + loss_vq_env) + self.lambda_con * loss_contrastive + self.lambda_reg * loss_reg
        
        return {
            "loss": L_total,
            "loss_recon": loss_recon,
            "loss_vq_act": loss_vq_act,
            "loss_vq_env": loss_vq_env,
            "loss_contrastive": loss_contrastive,
            "loss_reg": loss_reg,
            "z_va": z_va,
            "z_qa": z_qa,
            "z_ea": z_ea,
            "z_vi": z_vi,
            "z_qi": z_qi,
        }
    
    @torch.no_grad()
    def get_action_token(self,
                         frame_t : torch.Tensor,
                         frame_t_H: torch.Tensor,
                         ):
        f_t = self.feature_proj(self.extract_features(frame_t))
        f_t_H = self.feature_proj(self.extract_features(frame_t_H))
        z_va, _ = self.inv_encoder(f_t, f_t_H)
        z_qa, _, act_indices = self.quantize_on_frozen_codebook(z_va, self.act_codebook)
        return z_qa, act_indices


class TactileForwardDecoder(nn.Module):
    """Predicts the gloves at t+H from the frame t, the gloves at t and the action latent only."""

    def __init__(self,
                 model_dim: int,
                 n_layers: int,
                 n_heads: int,
                 act_latent_dim: int,
                 dropout: float):
        super().__init__()
        self.act_proj = nn.Linear(act_latent_dim, model_dim)
        self.layers = nn.ModuleList([
            SpatioBlock(model_dim, n_heads, dropout) for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(model_dim)

    def forward(self, f_t: torch.Tensor, tactile_tokens: torch.Tensor, z_qa: torch.Tensor) -> torch.Tensor:
        num_patches = f_t.shape[1]
        x = torch.cat([f_t, tactile_tokens], dim=1) + self.act_proj(z_qa).unsqueeze(1)
        x = x.unsqueeze(1)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x.squeeze(1))[:, num_patches:]


class TactileVDVAE(nn.Module):
    """VDVAE trained without action labels, whose action latent is pushed towards the fine movements of the hands by
    touch.

    The IDM only sees the video. Two forward models read its latents:
      - the video one predicts the DINOv3 patches of t+H from those of t, z_a and z_env;
      - the tactile one predicts the gloves at t+H (pressure, contacts, finger flexion) from the frame t, the gloves at
        t and z_a only. The gloves change with the fingers and the contacts, not with the camera or the arm, and z_a is
        its only way to know how they changed: z_a has to encode what the fingers did, read from the video.
    Touch is only a training target: the trained IDM runs on videos without gloves.

    tactile_target=False is the baseline: the tactile forward model is still trained, but on a detached z_a, so that
    its errors measure how much z_a knows about the fingers without being pushed to.
    """

    def __init__(self,
                 dino_repo: str,
                 dino_weights: str,
                 model_dim: int,
                 act_latent_dim: int,
                 env_latent_dim: int,
                 act_codebook_size: int,
                 env_codebook_size: int,
                 nhead: int,
                 enc_layers: int,
                 dec_layers: int,
                 tactile_dec_layers: int,
                 lambda_rec: float,
                 lambda_tactile: float,
                 lambda_vq: float,
                 lambda_reg: float,
                 pressure_weight: float,
                 contact_weight: float,
                 bend_weight: float,
                 contact_cells_weight: float,
                 contact_pos_weight: float,
                 commitment_weight: float,
                 vq_args: Optional[dict] = None,
                 tactile_target: bool = True):
        super().__init__()
        # poids des termes de la loss totale
        self.lambda_rec = lambda_rec
        self.lambda_tactile = lambda_tactile
        self.lambda_vq = lambda_vq
        self.lambda_reg = lambda_reg

        # ---------- vidéo ----------
        # DINOv3 ViT-B/16 gelé : images -> patchs de features (F = 768)
        self.feature_extractor = torch.hub.load(dino_repo, 'dinov3_vitb16', source='local', weights=dino_weights)
        self.feature_extractor.requires_grad_(False)
        self.feature_extractor.eval()
        feature_dim = self.feature_extractor.embed_dim

        self.feature_proj = nn.Linear(feature_dim, model_dim)                   # F -> D
        # IDM : (patchs t, patchs t+H) -> z_a (action) et z_env (environnement), avant quantification
        self.inv_encoder = InverseDynamicEncoder(model_dim=model_dim, n_layers=enc_layers, n_heads=nhead,
                                                 act_latent_dim=act_latent_dim, env_latent_dim=env_latent_dim, dropout=0.1)
        # modèle direct vidéo : (patchs t, z_a, z_env) -> tokens de t+H
        self.fwd_decoder = ForwardDynamicsDecoder(model_dim=model_dim, n_layers=dec_layers, n_heads=nhead,
                                                  act_latent_dim=act_latent_dim, env_latent_dim=env_latent_dim, dropout=0.1)
        # D -> F : changement des features DINOv3, initialisé à 0 (au départ, prédit « rien ne change »)
        self.feature_head = nn.Linear(model_dim, feature_dim)
        zero_init(self.feature_head)

        # ---------- toucher ----------
        self.tactile_target = tactile_target                                    # False : baseline, z_a lu détaché
        self.pressure_weight = pressure_weight
        self.contact_weight = contact_weight
        self.bend_weight = bend_weight
        self.contact_cells_weight = contact_cells_weight                        # poids en plus des cases en contact
        self.register_buffer('contact_pos_weight', torch.tensor(contact_pos_weight), persistent=False)   # BCE des contacts

        # gants à t -> 12 tokens (2 gants x 6 régions)
        self.tactile_encoder = TactileEncoder(model_dim)
        # (patchs t, tokens des gants à t, z_a) -> tokens des gants à t+H
        self.tactile_fwd_decoder = TactileForwardDecoder(model_dim=model_dim, n_layers=tactile_dec_layers, n_heads=nhead,
                                                         act_latent_dim=act_latent_dim, dropout=0.1)
        # tokens -> changement de pression, logits de contact, changement de flexion
        self.tactile_decoder = TactileDecoder(model_dim)

        # ---------- quantification ----------
        vq_args = dict(vq_args or {})
        self.act_vq = VectorQuantize(dim=act_latent_dim, codebook_size=act_codebook_size,
                                     commitment_weight=commitment_weight, **vq_args)
        self.env_vq = VectorQuantize(dim=env_latent_dim, codebook_size=env_codebook_size,
                                     commitment_weight=commitment_weight, **vq_args)

    def train(self, mode: bool = True):
        super().train(mode)
        self.feature_extractor.eval()  # stays frozen, Lightning sets the whole module to train mode
        return self

    @torch.no_grad()
    def extract_features(self, frames: torch.Tensor) -> torch.Tensor:
        """(B, T, 3, H, W) -> (B, T, P, F)"""
        B = frames.shape[0]
        tokens = self.feature_extractor.forward_features(frames.flatten(0, 1))["x_norm_patchtokens"]
        return rearrange(tokens, '(b t) p f -> b t p f', b=B)

    def encode(self, video_t: torch.Tensor, video_t_H: torch.Tensor):
        """The IDM, from the video only: latents before and after quantization, code indices and commitment losses."""
        z_va, z_vi = self.inv_encoder(video_t, video_t_H)
        z_qa, act_indices, loss_vq_act = self.act_vq(z_va)
        z_qi, env_indices, loss_vq_env = self.env_vq(z_vi)
        return z_va, z_vi, z_qa, z_qi, act_indices, env_indices, loss_vq_act, loss_vq_env

    def predict_tactile(self, context: torch.Tensor, tactile_t: torch.Tensor, z_a: torch.Tensor):
        """(N, P, D) patches of the frames t, (N, 2, 21, 21) gloves at t, (N, D_a) action latents -> the tactile decoder's
        outputs (pressure change, contact logits, bend change)."""
        if not self.tactile_target:
            # baseline : la loss tactile ne remonte ni dans z_a ni dans le contexte, elle n'entraîne que le modèle tactile
            context, z_a = context.detach(), z_a.detach()
        tokens = self.tactile_fwd_decoder(context, self.tactile_encoder(tactile_t), z_a)   # (N, 12, D)
        return self.tactile_decoder(tokens)

    def decode(self, features_t: torch.Tensor, video_t: torch.Tensor, tactile_t: torch.Tensor, z_qa: torch.Tensor, z_qi: torch.Tensor):
        """Both forward models: the DINOv3 patches of t+H, and the tactile decoder's outputs (pressure change, contact
        logits, bend change)."""
        # the video forward model predicts the change of the DINOv3 patches
        features_hat = features_t + self.feature_head(self.fwd_decoder(video_t, z_qa, z_qi))

        # the tactile forward model only gets z_a, not z_env
        return features_hat, self.predict_tactile(video_t, tactile_t, z_qa)

    def tactile_losses(self, tactile_prediction, tactile_t: torch.Tensor, tactile_t_H: torch.Tensor) -> Dict[str, torch.Tensor]:
        """The tactile loss and its terms, with the errors of the prediction and of the copy of the gloves at t."""
        delta_pressure, contact_logits, delta_bend = tactile_prediction
        # gant droit en miroir sur la disposition du gauche, puis séparation pression (151) / flexion (15) par gant
        cells_t, cells_t_H = canonical_cells(tactile_t), canonical_cells(tactile_t_H)
        pressure_t, pressure_t_H = cells_t[..., ALL_PRESSURE_CELLS], cells_t_H[..., ALL_PRESSURE_CELLS]
        bend_t, bend_t_H = cells_t[..., ALL_BEND_CELLS], cells_t_H[..., ALL_BEND_CELLS]
        contact_t, contact_t_H = pressure_t > CONTACT_THRESHOLD, pressure_t_H > CONTACT_THRESHOLD
        # le modèle prédit des changements : valeur à t+H = valeur à t + changement
        pressure_hat, bend_hat = pressure_t + delta_pressure, bend_t + delta_bend

        # the maps are sparse: without these weights, predicting no contact at all is already a good score
        cell_weights = 1.0 + self.contact_cells_weight * (contact_t | contact_t_H).to(pressure_t.dtype)
        loss_pressure = (cell_weights * (pressure_hat - pressure_t_H) ** 2).sum() / cell_weights.sum()
        loss_contact = F.binary_cross_entropy_with_logits(contact_logits, contact_t_H.to(contact_logits.dtype),
                                                          pos_weight=self.contact_pos_weight.to(contact_logits.dtype))
        loss_bend = F.mse_loss(bend_hat, bend_t_H)

        return {
            "loss_tactile": self.pressure_weight * loss_pressure + self.contact_weight * loss_contact + self.bend_weight * loss_bend,
            "loss_pressure": loss_pressure.detach(),
            "loss_contact": loss_contact.detach(),
            "loss_bend": loss_bend.detach(),
            # baselines "nothing changes" for each error
            "pressure_mae": (pressure_hat - pressure_t_H).abs().mean().detach(),
            "pressure_mae_copy": (pressure_t - pressure_t_H).abs().mean(),
            "bend_mae": (bend_hat - bend_t_H).abs().mean().detach(),
            "bend_mae_copy": (bend_t - bend_t_H).abs().mean(),
            "contact_f1": f1_score(contact_logits > 0, contact_t_H),
            "contact_f1_copy": f1_score(contact_t, contact_t_H),
        }

    @staticmethod
    def predicted_maps(tactile_prediction, tactile_t: torch.Tensor) -> torch.Tensor:
        """The predicted gloves at t+H as (N, 2, 21, 21) maps, as the dataset draws them."""
        delta_pressure, _, delta_bend = tactile_prediction
        cells_t = canonical_cells(tactile_t)
        pressure = (cells_t[..., ALL_PRESSURE_CELLS] + delta_pressure).clamp(0, 1)
        bend = (cells_t[..., ALL_BEND_CELLS] + delta_bend).clamp(0, 1)
        return cells_to_maps(pressure, bend)

    @torch.no_grad()
    def visualize(self, frames: torch.Tensor, tactile: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Predictions of every transition of the clips, with the inferred action latents ('recon') and with action codes
        drawn at random from the codebook ('imagined', environment latents kept). frames (B, T+1, 3, H, W), tactile
        (B, T+1, 2, 21, 21) -> features_* (B, T, P, F) and tactile_* (B, T, 2, 21, 21) for the frames 1..T."""
        B = frames.shape[0]
        features = self.extract_features(frames)
        features_t, features_t_H = features[:, :-1].flatten(0, 1), features[:, 1:].flatten(0, 1)
        tactile_t = tactile[:, :-1].flatten(0, 1)
        video_t, video_t_H = self.feature_proj(features_t), self.feature_proj(features_t_H)
        _, _, z_qa, z_qi, _, _, _, _ = self.encode(video_t, video_t_H)
        random_indices = torch.randint(0, self.act_vq.codebook_size, (z_qa.shape[0],), device=z_qa.device)
        z_random = self.act_vq.get_output_from_indices(random_indices).to(z_qa.dtype)

        outputs = {"features_target": features[:, 1:], "tactile_target": tactile[:, 1:]}
        for name, z in (("recon", z_qa), ("imagined", z_random)):
            features_hat, tactile_prediction = self.decode(features_t, video_t, tactile_t, z, z_qi)
            outputs[f"features_{name}"] = features_hat.unflatten(0, (B, -1))
            outputs[f"tactile_{name}"] = self.predicted_maps(tactile_prediction, tactile_t).unflatten(0, (B, -1))
        return outputs

    def forward(self, frames: torch.Tensor, tactile: torch.Tensor, rel_t: Optional[torch.Tensor] = None,
                shuffle_latent: bool = False) -> Dict[str, torch.Tensor]:
        """frames (B, T+1, 3, H, W), tactile (B, T+1, 2, 21, 21), rel_t (B, T). Every pair of consecutive frames is a
        transition, except the ones repeating a frame to pad a short episode. shuffle_latent gives both forward models
        the latents of other transitions: how much worse they get measures how much they rely on the latents."""
        features = self.extract_features(frames)                                          # (B, T+1, P, F)
        # transitions gardées : pas celles qui répètent une frame (rel_t = 0, épisode trop court)
        keep = (rel_t > 0).flatten() if rel_t is not None else torch.ones_like(tactile[:, 1:, 0, 0, 0], dtype=torch.bool).flatten()
        features_t, features_t_H = features[:, :-1].flatten(0, 1)[keep], features[:, 1:].flatten(0, 1)[keep]   # (N, P, F)
        tactile_t, tactile_t_H = tactile[:, :-1].flatten(0, 1)[keep], tactile[:, 1:].flatten(0, 1)[keep]       # (N, 2, 21, 21)

        video_t, video_t_H = self.feature_proj(features_t), self.feature_proj(features_t_H)                   # (N, P, D)
        z_va, z_vi, z_qa, z_qi, act_indices, env_indices, loss_vq_act, loss_vq_env = self.encode(video_t, video_t_H)
        if shuffle_latent:
            permutation = torch.randperm(z_qa.shape[0], device=z_qa.device)
            z_qa, z_qi = z_qa[permutation], z_qi[permutation]

        features_hat, tactile_prediction = self.decode(features_t, video_t, tactile_t, z_qa, z_qi)
        loss_recon = F.mse_loss(features_hat, features_t_H)
        outputs = self.tactile_losses(tactile_prediction, tactile_t, tactile_t_H)

        loss_reg = z_vi.abs().mean()
        outputs.update({
            "loss": self.lambda_rec * loss_recon + self.lambda_tactile * outputs["loss_tactile"]
                    + self.lambda_vq * (loss_vq_act + loss_vq_env) + self.lambda_reg * loss_reg,
            "loss_recon": loss_recon,
            "loss_recon_copy": F.mse_loss(features_t, features_t_H),
            "loss_vq_act": loss_vq_act,
            "loss_vq_env": loss_vq_env,
            "loss_reg": loss_reg,
            "act_codes_used": act_indices.unique().numel() * 1.0,
            "env_codes_used": env_indices.unique().numel() * 1.0,
        })
        return outputs

    @torch.no_grad()
    def get_action_token(self, frame_t: torch.Tensor, frame_t_H: torch.Tensor):
        """(B, 3, H, W) twice -> quantized action latents and their indices, from the video only."""
        features = self.extract_features(torch.stack([frame_t, frame_t_H], dim=1))
        _, _, z_qa, _, act_indices, _, _, _ = self.encode(self.feature_proj(features[:, 0]), self.feature_proj(features[:, 1]))
        return z_qa, act_indices


class ResidualActVAE(nn.Module):
    def __init__(self,
                 action_dim: int,
                 model_dim: int,
                 latent_dim: int,
                 num_quantizers: int,
                 num_latents: int, 
                 enc_layers: int,
                 dec_layers: int,
                 nhead: int,
                 dropout: float,
                 codebook_size: int,
                 codebook_dim: int,
                 decay: float,
                 commitment_weight: float,
                 kmeans_init: bool,
                 ):
        super().__init__()

        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.num_quantizers = num_quantizers
        self.num_latents = num_latents
        self.enc_layers = enc_layers
        self.dec_layers = dec_layers
        self.nhead = nhead
        self.dropout = dropout

        self.rvq = ResidualVQ(
            dim=action_dim,
            num_quantizers=num_quantizers,
            codebook_size=num_latents,
            decay=decay,
            commitment_weight=commitment_weight,
            kmeans_init=kmeans_init,
            codebook_dim=codebook_dim
        )

        self.input_proj = nn.Linear(action_dim, latent_dim)
        self.pos_embedding = nn.Parameter(torch.randn(1, 500, model_dim))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=model_dim, 
            nhead=nhead, 
            dim_feedforward=model_dim * 4, 
            dropout=dropout, 
            batch_first=True,
            norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=enc_layers)
        
        self.to_latent = nn.Linear(model_dim, latent_dim)


        self.latent_proj = nn.Linear(latent_dim, model_dim)
        dec_layer = nn.TransformerEncoderLayer(
            d_model=model_dim, 
            nhead=nhead, 
            dim_feedforward=model_dim * 4, 
            dropout=dropout, 
            batch_first=True,
            norm_first=True
        )
        self.decoder = nn.TransformerEncoder(dec_layer, num_layers=dec_layers)
        
        self.output_proj = nn.Linear(model_dim, action_dim)

    def encode(self, x):
        return self.encoder(self.input_proj(x) + self.pos_embedding[:, :x.shape[1], :])

    def decode(self, z_q):
        dec_in = self.latent_proj(z_q) + self.pos_embedding[:, :z_q.shape[1], :]
        out = self.decoder(dec_in)
        actions_recon_flat = self.output_proj(out)
        actions_recon = rearrange(actions_recon_flat, 'b t (p c) -> b t p c', p=88, c=3)
        return actions_recon
    
    def forward(self, actions: torch.Tensor):
        B,T =actions.shape[:2]
        x = rearrange(actions, 'b t p c -> b t (p c)') 
        z_e = self.encode(x)
        z_e = self.to_latent(z_e)

        z_q, indices, vq_loss = self.rvq(z_e)
        action_recons = self.decode(z_q)
        recon_loss = F.mse_loss(action_recons, actions)
        total_loss = recon_loss + vq_loss.mean()

        return {
            "recon_actions": action_recons,
            "recon_loss": recon_loss,
            "vq_loss": vq_loss.mean(),
            "z_q": z_q,
            "indices": indices,
            "z_e": z_e,
            "loss": total_loss
        }


class ActVAE(nn.Module):
    def __init__(self, 
                 action_dim=264,       
                 model_dim=512,        
                 latent_dim=512, 
                 num_latents=256,       
                 enc_layers=12,        
                 dec_layers=12,       
                 nhead=8,
                 dropout=0.1):
        super(ActVAE, self).__init__()
        
        self.action_dim = action_dim
        
        self.input_proj = nn.Linear(action_dim, model_dim)
        
        self.pos_embedding = nn.Parameter(torch.randn(1, 500, model_dim))
        
        enc_layer = nn.TransformerEncoderLayer(
            d_model=model_dim, 
            nhead=nhead, 
            dim_feedforward=model_dim * 4, 
            dropout=dropout, 
            batch_first=True,
            norm_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=enc_layers)
        
        self.to_latent = nn.Linear(model_dim, latent_dim)
        
        self.vq = VectorQuantize(
            dim=model_dim,
            codebook_size=num_latents,
            codebook_dim=latent_dim,
            commitment_weight=1.0
        )
        
        self.latent_proj = nn.Linear(latent_dim, model_dim)
        dec_layer = nn.TransformerEncoderLayer(
            d_model=model_dim, 
            nhead=nhead, 
            dim_feedforward=model_dim * 4, 
            dropout=dropout, 
            batch_first=True,
            norm_first=True
        )
        self.decoder = nn.TransformerEncoder(dec_layer, num_layers=dec_layers)
        
        self.output_proj = nn.Linear(model_dim, action_dim)

    def forward(self, actions):

        B, T = actions.shape[:2]
        x = rearrange(actions, 'b t p c -> b t (p c)') 
        z_e = self.encode(x)
        z_e = self.to_latent(z_e)
        
        z_q, indices, vq_loss = self.vq(z_e)
        
        actions_recon = self.decode(z_q)

        
        recon_loss = nn.functional.mse_loss(actions_recon, actions)
        total_loss = recon_loss + vq_loss

  

        return {
            "recon_actions": actions_recon,
            "recon_loss": recon_loss,
            "z_q": z_q,
            "indices": indices,
            "vq_loss": vq_loss,
            "loss": total_loss
        }
    
    def encode(self, x):
        return self.encoder(self.input_proj(x) + self.pos_embedding[:, :x.shape[1], :])
    
    def decode(self, z_q):
        dec_in = self.latent_proj(z_q) + self.pos_embedding[:, :z_q.shape[1], :]
        out = self.decoder(dec_in)
        actions_recon_flat = self.output_proj(out)
        actions_recon = rearrange(actions_recon_flat, 'b t (p c) -> b t p c', p=88, c=3)
        return actions_recon


class LAM(nn.Module):
    """Latent Action Model (LAPA / Genie) : apprend sans labels une action discrète par transition de frames.

    Principe : l'encodeur (STTransformer avec readout) voit toute la vidéo et résume chaque transition t -> t+1 en un
    vecteur ; le quantificateur (VQ) le remplace par le code le plus proche d'un petit codebook (8 codes) ; le décodeur
    doit reconstruire la frame t+1 à partir de la frame t et de ce seul code. Comme le code ne porte que ~3 bits, il est
    poussé à encoder ce qui change (le mouvement) plutôt que l'apparence, que le décodeur a déjà via la frame t.

    Exemple utilisé dans les commentaires (train_tactile_lam) : B=2 clips, T=5 frames 128x160, extracteur Identity
    (patchs de 16 -> P=80 tokens de F=512), encodeur STTransformer causal, décodeur Transformer spatial.
    """

    def __init__(self,
                 encoder,
                 decoder,
                 vq,
                 feature_extractor,
                 perceptual_regularizer=None,
                 num_register_tokens=0,
                 register_dropout_mean=0.0,
                 register_dropout_std=0.0,
                 recon_change_threshold=None,
                 action_per_patch=False,
                 action_window=1):
        super().__init__()
        # None : MSE sur toute l'image ; sinon MSE des seuls patchs qui changent de plus que ce seuil entre t et t+1
        self.recon_change_threshold = recon_change_threshold
        # False : une action par transition (le readout). True : une action par patch et par transition, le token de sortie
        # de chaque patch est quantifié (même codebook pour tous) et le décodeur l'ajoute au patch de même position.
        self.action_per_patch = action_per_patch
        # Avec action_per_patch : taille (hauteur, largeur) en patchs des fenêtres qui reçoivent chacune une action. 1 : une
        # action par patch. (2, 2) sur une grille 8 x 10 : 4 x 5 = 20 fenêtres de 4 patchs, donc 20 actions par transition.
        # Les tokens de sortie des patchs d'une fenêtre sont concaténés puis projetés en un vecteur (couche apprise), et le
        # décodeur ajoute l'action d'une fenêtre à chacun de ses patchs.
        self.action_window = (action_window, action_window) if isinstance(action_window, int) else tuple(int(s) for s in action_window)
        if action_per_patch:
            grid_h, grid_w = encoder.grid                                               # (8, 10)
            win_h, win_w = self.action_window
            assert grid_h % win_h == 0 and grid_w % win_w == 0, \
                f"la fenêtre {self.action_window} doit diviser la grille de patchs {encoder.grid}"
            self.window_grid = (grid_h // win_h, grid_w // win_w)                       # (4, 5) fenêtres
            if self.action_window != (1, 1):
                dim = encoder.temporal_pos_embedding.weight.shape[1]
                self.window_pool = nn.Linear(win_h * win_w * dim, dim)                  # (4 x 512) -> 512
        assert action_per_patch or getattr(encoder, 'use_spatial_attention', True), \
            "encodeur sans attention spatiale : le readout ne reçoit rien des patchs, il faut action_per_patch=True"
        self.encoder = encoder                                  # STTransformer(add_readout_token=True) : vidéo -> actions continues
        self.decoder = decoder                                  # Transformer ou STTransformer : (frame t, action) -> frame t+1
        self.vq = vq                                            # quantificateur (VQ, NSVQ, FSQ...) : action continue -> code
        self.feature_extractor = feature_extractor              # images -> tokens (gelé), et tokens -> images + loss
        self.perceptual_regularizer = perceptual_regularizer    # optionnel : réseau gelé pour une loss perceptuelle

        # Registres : tokens appris ajoutés à chaque frame, qui peuvent transporter de l'information de l'encodeur au
        # décodeur en plus de l'action ; chaque registre est masqué avec une probabilité p ~ N(mean, std) par clip
        self.num_register_tokens = num_register_tokens
        self.register_dropout_mean = register_dropout_mean
        self.register_dropout_std = register_dropout_std

        if num_register_tokens:
            # (1, R, D), avec D lu sur la table des positions de l'encodeur ; initialisés presque à zéro
            self.register_tokens = nn.Parameter(torch.zeros(1, num_register_tokens, encoder.temporal_pos_embedding.weight.shape[1]))
            nn.init.normal_(self.register_tokens, std=1e-6)


    def forward(self, x):
        '''
        arguments:
        x: torch.Tensor, shape (batch_size, seq_len, channels, height, width)
        returns: dict des losses (recon, perceptual, commit), des codes (indices) et actions quantifiées, des tokens
                 d'entrée et reconstruits, et de la vidéo reconstruite (frames 1..T-1)
        '''
        # 1. Images -> tokens. Pas de gradient : l'extracteur n'est pas entraîné (avec Identity, sa projection
        #    768 -> 512 reste donc aléatoire ; seul son to_image, utilisé dans compute_loss, est appris)
        with torch.no_grad():
            features = self.feature_extractor(x)                                            # Extract image features or simply patchfy and project if working in image space
                                                                                            # (2, 5, 3, 128, 160) -> (2, 5, 80, 512)

        B, T, P, F = features.shape                                                         # B=2, T=5, P=80, F=512
        # 2. Masque d'attention spatiale, True = token ignoré. Pour les patchs, tout est False : rien n'est masqué.
        attention_mask = torch.zeros((B, P), dtype=torch.bool, device=x.device)         # Attention mask for the patches (False means keep, True means mask)
                                                                                            # (2, 80)

        if hasattr(self, 'register_tokens'):
            # Taux de masquage tiré par clip : p ~ N(mean, std), borné à [0, 1]
            p = torch.clamp(torch.normal(self.register_dropout_mean, self.register_dropout_std, size=(B,), device=x.device), 0.0, 1.0).unsqueeze(1)   # (B, 1)
            # Chaque registre est masqué avec la probabilité p de son clip
            register_attention_mask = (torch.rand((B, self.num_register_tokens), device=x.device) < p)              # (B, R)

            # Les registres sont placés avant les patchs : leur masque aussi
            attention_mask = torch.cat([register_attention_mask, attention_mask], dim=-1)                          # (B, R + 80)
            # Les mêmes registres appris pour chaque clip et chaque frame
            register_tokens = repeat(self.register_tokens, '1 n d -> b t n d', b=B, t=T)                            # (B, T, R, 512)
        else:
            register_tokens, register_readouts = None, None

        # Le même masque pour toutes les frames
        attention_mask = repeat(attention_mask, 'b p -> b t p', b=B, t=T)                  # (2, 5, 80)

        # 3. Encodeur : logits = tous les tokens de sortie, readout = le token readout de chaque frame
        logits, readout = self.encode(features, registers=register_tokens, attention_mask=attention_mask)   # (2, 5, 81, 512), (2, 5, 512)
        # Avec l'attention causale, le readout de la frame t a vu les frames 0..t : il décrit la transition t-1 -> t.
        # Celui de la frame 0 n'a vu qu'une image, il ne décrit aucune transition : on le retire. Il reste T-1 = 4 actions.
        # 4. Quantification : chaque action continue est remplacée par le code le plus proche du codebook.
        #    action_tokens (2, 4, 512) : les codes, avec gradient straight-through vers l'encodeur ; indices (2, 4) : leurs
        #    numéros (0..7) ; commit_loss : rapproche les sorties de l'encodeur de leurs codes.
        #    Avec action_per_patch : action_tokens (2, 4, 80, 512) et indices (2, 4, 80), une action par patch.
        action_tokens, indices, commit_loss = self.quantize_actions(logits, readout)

        if register_tokens is not None:
            # Les registres de sortie de l'encodeur (frames 1..T-1) sont passés au décodeur, comme les actions
            register_readouts = logits[:, 1:, :self.num_register_tokens, :]                                                                     # Ignore the first register token, it doesn't represent any transition
                                                                                                                                                # (B, 4, R, 512)

        # 5. Décodeur : à partir des tokens des frames 0..T-2 et de l'action de chaque transition, prédire les tokens
        #    des frames 1..T-1. features[:, :-1] : la dernière frame n'a pas de suivante, elle ne sert que de cible.
        #    Les actions[:, i] (transition i -> i+1) sont ajoutées aux patchs de la frame i.
        logits = self.decode(features[:, :-1], actions=action_tokens, registers=register_readouts, attention_mask=attention_mask[:, :-1])       # Ignore the last frame, since there is no target for it
                                                                                                                                                # (2, 4, R + 80, 512)
        logits = logits[:, :, self.num_register_tokens:, :]                                                                                     # Remove the register tokens from the decoder output
                                                                                                                                                # (2, 4, 80, 512)
        # 6. Loss de reconstruction contre les frames 1..T-1. Avec Identity : les tokens prédits sont remis en pixels
        #    (to_image + sigmoid) et comparés aux images x[:, 1:] ; avec DINO : comparés aux features[:, 1:].
        #    recon_video (2, 4, 3, 128, 160) : les images prédites
        recon_loss, recon_video, recon_metrics = reconstruction_loss(self.feature_extractor, logits, x, features, self.recon_change_threshold,
                                                                  self.window_change if hasattr(self, 'window_pool') else None)  # The first frame of x is not used as a target

        if self.perceptual_regularizer is not None:
            # 7. Loss perceptuelle (optionnelle) : distance entre les features d'un réseau gelé sur les vraies images et
            #    sur les images reconstruites. Le gradient passe par recon_video, pas par la cible.
            with torch.no_grad():
                ground_truth_features = self.perceptual_regularizer(x[:, 1:])
            reconstruction_features = self.perceptual_regularizer(recon_video)
            perceptual_loss, _ = self.perceptual_regularizer.compute_loss(ground_truth_features, None, reconstruction_features)
        else:
            perceptual_loss = 0.0

        # La loss totale (recon + poids * commit + poids * perceptual) est assemblée dans le module Lightning
        return dict(recon_loss=recon_loss, perceptual_loss=perceptual_loss, commit_loss=commit_loss, indices=indices, action_tokens=action_tokens, features=features, recon_features=logits, recon_video=recon_video, **recon_metrics)

    def encode(self, x, registers=None, attention_mask=None):
        # tokens (B, T, P, D) -> (tous les tokens de sortie, readouts (B, T, D))
        return self.encoder(x, registers=registers, attention_mask=attention_mask)

    def action_latents(self, logits, readout):
        '''
        Sorties de l'encodeur -> actions continues des transitions, avant quantification. La frame 0 est retirée : elle
        n'a vu qu'une image, elle ne décrit aucune transition.
        logits: (B, T, R + P + 1, D) tous les tokens de sortie, dans l'ordre [registres, patchs, readout]
        readout: (B, T, D)
        returns: (B, T-1, D), ou (B, T-1, G, D) avec action_per_patch : une action par fenêtre de patchs (G = P si
                 action_window vaut 1)
        '''
        if not self.action_per_patch:
            return readout[:, 1:]                                                       # (2, 4, 512)
        latent = logits[:, 1:, self.num_register_tokens:-1]                             # (2, 4, 80, 512)
        if hasattr(self, 'window_pool'):
            # Les patchs d'une même fenêtre sont regroupés (ordre ligne par ligne, comme l'extracteur), concaténés et projetés
            win_h, win_w = self.action_window
            grid_h, grid_w = self.window_grid
            latent = rearrange(latent, 'b t (gh wh gw ww) d -> b t (gh gw) (wh ww d)', gh=grid_h, wh=win_h, gw=grid_w, ww=win_w)   # (2, 4, 20, 2048)
            latent = self.window_pool(latent)                                           # (2, 4, 20, 512)
        return latent

    def quantize_actions(self, logits, readout):
        '''
        Sorties de l'encodeur -> actions quantifiées des transitions.
        returns: action_tokens (B, T-1, D), indices (B, T-1), commit_loss ; avec action_per_patch : (B, T-1, P, D) et
                 (B, T-1, P). Sans codebook (quantificateur continu), indices vaut None.
        '''
        latent = self.action_latents(logits, readout)
        if not self.action_per_patch:
            return self.vq.quantize(latent)
        # Le quantificateur attend (lot, séquence, D) : les patchs sont rangés dans l'axe de la séquence, puis remis en place
        B, T, P, D = latent.shape                                                       # (2, 4, 80, 512)
        action_tokens, indices, commit_loss = self.vq.quantize(latent.reshape(B, T * P, D))        # (2, 320, 512), (2, 320)
        action_tokens = action_tokens.reshape(B, T, P, D)
        indices = indices.reshape(B, T, P) if indices is not None else None
        return action_tokens, indices, commit_loss

    def windows_to_patches(self, actions):
        '''Une action par fenêtre (B, T, G, D) -> la même action recopiée sur chaque patch de sa fenêtre (B, T, P, D).'''
        win_h, win_w = self.action_window
        grid_h, grid_w = self.window_grid
        return repeat(actions, 'b t (gh gw) d -> b t (gh wh gw ww) d', gh=grid_h, gw=grid_w, wh=win_h, ww=win_w)

    def patches_to_windows(self, maps):
        '''Carte par patch (..., P) -> moyenne par fenêtre (..., G). Identité sans fenêtre. Utilisé par l'évaluation.'''
        if not hasattr(self, 'window_pool'):
            return maps
        win_h, win_w = self.action_window
        grid_h, grid_w = self.window_grid
        return reduce(maps, '... (gh wh gw ww) -> ... (gh gw)', 'mean', gh=grid_h, wh=win_h, gw=grid_w, ww=win_w)

    def window_change(self, change):
        '''Changement par patch (B, T, P) -> changement maximal de sa fenêtre, recopié sur chaque patch (B, T, P).
        Avec des actions par fenêtre, la loss sur les patchs qui changent devient une loss sur les fenêtres qui changent :
        une fenêtre compte en entier dès qu'un de ses patchs change (le max, pas la moyenne, qui diluerait un petit
        mouvement d'autant plus que la fenêtre est grande).'''
        win_h, win_w = self.action_window
        grid_h, grid_w = self.window_grid
        dims = dict(gh=grid_h, gw=grid_w, wh=win_h, ww=win_w)
        window_max = reduce(change, 'b t (gh wh gw ww) -> b t (gh gw)', 'max', **dims)
        return repeat(window_max, 'b t (gh gw) -> b t (gh wh gw ww)', **dims)

    def decode(self, x, actions, registers=None, attention_mask=None):
        # tokens des frames t (B, T-1, P, D) + actions (B, T-1, D), (B, T-1, G, D) ou (B, T-1, P, D) -> tokens prédits
        if hasattr(self, 'window_pool') and actions.dim() == 4:
            actions = self.windows_to_patches(actions)                                  # (2, 4, 20, 512) -> (2, 4, 80, 512)
        return self.decoder(x, actions, registers=registers, attention_mask=attention_mask)

    def get_latent_actions(self, x):
        '''
        Inférence : les actions latentes d'une vidéo, sans décodeur ni loss.
        arguments:
        x: torch.Tensor, shape (batch_size, seq_len, channels, height, width)
        returns: action_tokens (batch_size, seq_len - 1, D) les codes, indices (batch_size, seq_len - 1) leurs numéros ;
                 avec action_per_patch : (batch_size, seq_len - 1, P, D) et (batch_size, seq_len - 1, P)
        '''
        features = self.feature_extractor(x)                                            # Extract image features or simply patchfy and project if working in image space

        # Sans registres ni masque
        logits, readout = self.encode(features)
        action_tokens, indices, commit_loss = self.quantize_actions(logits, readout)

        return action_tokens, indices


class TactileLAM(nn.Module):
    """LAM (LAPA) whose action tokens are also pushed towards the fine movements of the hands by touch.

    The video part is LAM's: the spatio-temporal encoder reads the clip and outputs one action token per transition, the
    decoder predicts the frame t+1 from the frame t and its action token. Added: a tactile forward model predicts the
    gloves at t+1 from the features of the frame t, the gloves at t and the action token. LAM has a single latent, so
    the action tokens carry everything touch requires. Touch is only a training target: get_latent_actions still reads
    the video only.

    tactile_target=False is the baseline: the tactile forward model is still trained, but on detached action tokens,
    so that its errors measure how much they know about the fingers without being pushed to.

    Exemple utilisé dans les commentaires (train_tactile_lam) : B=2 clips, T=5 frames 128x160, extracteur Identity
    (patchs de 16 -> P=80 tokens de D=512), donc N = B*(T-1) = 8 transitions.
    """

    def __init__(self,
                 encoder,
                 decoder,
                 vq,
                 feature_extractor,
                 model_dim: int,
                 nhead: int,
                 tactile_dec_layers: int,
                 pressure_weight: float,
                 contact_weight: float,
                 bend_weight: float,
                 contact_cells_weight: float,
                 contact_pos_weight: float,
                 tactile_target: bool = True,
                 perceptual_regularizer=None,
                 num_register_tokens=0,
                 register_dropout_mean=0.0,
                 register_dropout_std=0.0,
                 recon_change_threshold=None):
        super().__init__()
        # None : MSE sur toute l'image ; sinon MSE des seuls patchs qui changent de plus que ce seuil entre t et t+1
        self.recon_change_threshold = recon_change_threshold
        # ---------- vidéo (LAM) ----------
        self.encoder = encoder                                  # STTransformer(add_readout_token=True) : vidéo -> actions continues
        self.decoder = decoder                                  # Transformer ou STTransformer : (frame t, action) -> frame t+1
        self.vq = vq                                            # quantificateur (VQ, NSVQ, FSQ...) : action continue -> code
        self.feature_extractor = feature_extractor              # images -> tokens (gelé), et tokens -> images + loss
        self.perceptual_regularizer = perceptual_regularizer    # optionnel : réseau gelé pour une loss perceptuelle

        # Registres : tokens appris ajoutés à chaque frame, qui peuvent transporter de l'information de l'encodeur au
        # décodeur en plus de l'action ; chaque registre est masqué avec une probabilité p ~ N(mean, std) par clip
        self.num_register_tokens = num_register_tokens
        self.register_dropout_mean = register_dropout_mean
        self.register_dropout_std = register_dropout_std

        if num_register_tokens:
            # (1, R, D), avec D lu sur la table des positions de l'encodeur ; initialisés presque à zéro
            self.register_tokens = nn.Parameter(torch.zeros(1, num_register_tokens, encoder.temporal_pos_embedding.weight.shape[1]))
            nn.init.normal_(self.register_tokens, std=1e-6)

        # ---------- toucher ----------
        self.tactile_target = tactile_target                                    # False : baseline, actions lues détachées
        self.pressure_weight = pressure_weight
        self.contact_weight = contact_weight
        self.bend_weight = bend_weight
        self.contact_cells_weight = contact_cells_weight                        # poids en plus des cases en contact
        self.register_buffer('contact_pos_weight', torch.tensor(contact_pos_weight), persistent=False)   # BCE des contacts

        # gants à t -> 12 tokens (2 gants x 6 régions)
        self.tactile_encoder = TactileEncoder(model_dim)
        # (patchs t, tokens des gants à t, action) -> tokens des gants à t+1 ; l'action est un token de LAM (dim D)
        self.tactile_fwd_decoder = TactileForwardDecoder(model_dim=model_dim, n_layers=tactile_dec_layers, n_heads=nhead,
                                                         act_latent_dim=model_dim, dropout=0.1)
        # tokens -> changement de pression, logits de contact, changement de flexion
        self.tactile_decoder = TactileDecoder(model_dim)

    def encode(self, x, registers=None, attention_mask=None):
        # tokens (B, T, P, D) -> (tous les tokens de sortie, readouts (B, T, D))
        return self.encoder(x, registers=registers, attention_mask=attention_mask)

    def decode(self, x, actions, registers=None, attention_mask=None):
        # tokens des frames t (B, T-1, P, D) + actions (B, T-1, D) -> tokens prédits des frames t+1
        return self.decoder(x, actions, registers=registers, attention_mask=attention_mask)

    def predict_tactile(self, context: torch.Tensor, tactile_t: torch.Tensor, z_a: torch.Tensor):
        """(N, P, D) patches of the frames t, (N, 2, 21, 21) gloves at t, (N, D) action tokens -> the tactile decoder's
        outputs (pressure change, contact logits, bend change)."""
        if not self.tactile_target:
            # baseline : la loss tactile ne remonte pas dans les actions, elle n'entraîne que le modèle tactile
            context, z_a = context.detach(), z_a.detach()
        tokens = self.tactile_fwd_decoder(context, self.tactile_encoder(tactile_t), z_a)   # (N, 12, D)
        return self.tactile_decoder(tokens)

    def tactile_losses(self, tactile_prediction, tactile_t: torch.Tensor, tactile_t_H: torch.Tensor) -> Dict[str, torch.Tensor]:
        """The tactile loss and its terms, with the errors of the prediction and of the copy of the gloves at t."""
        delta_pressure, contact_logits, delta_bend = tactile_prediction
        # gant droit en miroir sur la disposition du gauche, puis séparation pression (151) / flexion (15) par gant
        cells_t, cells_t_H = canonical_cells(tactile_t), canonical_cells(tactile_t_H)
        pressure_t, pressure_t_H = cells_t[..., ALL_PRESSURE_CELLS], cells_t_H[..., ALL_PRESSURE_CELLS]
        bend_t, bend_t_H = cells_t[..., ALL_BEND_CELLS], cells_t_H[..., ALL_BEND_CELLS]
        contact_t, contact_t_H = pressure_t > CONTACT_THRESHOLD, pressure_t_H > CONTACT_THRESHOLD
        # le modèle prédit des changements : valeur à t+1 = valeur à t + changement
        pressure_hat, bend_hat = pressure_t + delta_pressure, bend_t + delta_bend

        # the maps are sparse: without these weights, predicting no contact at all is already a good score
        cell_weights = 1.0 + self.contact_cells_weight * (contact_t | contact_t_H).to(pressure_t.dtype)
        loss_pressure = (cell_weights * (pressure_hat - pressure_t_H) ** 2).sum() / cell_weights.sum()
        loss_contact = F.binary_cross_entropy_with_logits(contact_logits, contact_t_H.to(contact_logits.dtype),
                                                          pos_weight=self.contact_pos_weight.to(contact_logits.dtype))
        loss_bend = F.mse_loss(bend_hat, bend_t_H)

        return {
            "loss_tactile": self.pressure_weight * loss_pressure + self.contact_weight * loss_contact + self.bend_weight * loss_bend,
            "loss_pressure": loss_pressure.detach(),
            "loss_contact": loss_contact.detach(),
            "loss_bend": loss_bend.detach(),
            # baselines "nothing changes" for each error
            "pressure_mae": (pressure_hat - pressure_t_H).abs().mean().detach(),
            "pressure_mae_copy": (pressure_t - pressure_t_H).abs().mean(),
            "bend_mae": (bend_hat - bend_t_H).abs().mean().detach(),
            "bend_mae_copy": (bend_t - bend_t_H).abs().mean(),
            "contact_f1": f1_score(contact_logits > 0, contact_t_H),
            "contact_f1_copy": f1_score(contact_t, contact_t_H),
        }

    @staticmethod
    def predicted_maps(tactile_prediction, tactile_t: torch.Tensor) -> torch.Tensor:
        """The predicted gloves at t+1 as (N, 2, 21, 21) maps, as the dataset draws them."""
        delta_pressure, _, delta_bend = tactile_prediction
        cells_t = canonical_cells(tactile_t)
        pressure = (cells_t[..., ALL_PRESSURE_CELLS] + delta_pressure).clamp(0, 1)
        bend = (cells_t[..., ALL_BEND_CELLS] + delta_bend).clamp(0, 1)
        return cells_to_maps(pressure, bend)

    def forward(self, x, tactile):
        """
        arguments:
        x: torch.Tensor, shape (batch_size, seq_len, channels, height, width)
        tactile: torch.Tensor, shape (batch_size, seq_len, 2, 21, 21), the gloves of every frame
        returns: the video losses (recon, perceptual, commit), the codes, the tactile losses and metrics, and
        tactile_prediction (the tactile decoder's outputs for every transition, flattened over batch and time)
        """
        # 1. Images -> tokens, sans gradient : l'extracteur n'est pas entraîné
        with torch.no_grad():
            features = self.feature_extractor(x)                                            # (2, 5, 80, 512)

        B, T, P, F = features.shape
        # 2. Masque d'attention spatiale, True = token ignoré ; rien n'est masqué pour les patchs
        attention_mask = torch.zeros((B, P), dtype=torch.bool, device=x.device)            # (2, 80)

        if hasattr(self, 'register_tokens'):
            # taux de masquage tiré par clip, puis chaque registre masqué avec cette probabilité
            p = torch.clamp(torch.normal(self.register_dropout_mean, self.register_dropout_std, size=(B,), device=x.device), 0.0, 1.0).unsqueeze(1)
            register_attention_mask = (torch.rand((B, self.num_register_tokens), device=x.device) < p)              # (B, R)

            attention_mask = torch.cat([register_attention_mask, attention_mask], dim=-1)                          # (B, R + 80)
            register_tokens = repeat(self.register_tokens, '1 n d -> b t n d', b=B, t=T)                            # (B, T, R, D)
        else:
            register_tokens, register_readouts = None, None

        attention_mask = repeat(attention_mask, 'b p -> b t p', b=B, t=T)                  # (2, 5, 80)

        # 3. Encodeur spatio-temporel causal : le readout de la frame t résume la transition t-1 -> t
        logits, readout = self.encode(features, registers=register_tokens, attention_mask=attention_mask)   # (2, 5, 81, 512), (2, 5, 512)
        readout = readout[:, 1:, :]                                                        # la frame 0 ne décrit aucune transition -> (2, 4, 512)
        # 4. Quantification : chaque action devient l'un des codes du codebook (straight-through vers l'encodeur)
        action_tokens, indices, commit_loss = self.vq.quantize(readout)                     # (2, 4, 512), (2, 4), scalaire

        if register_tokens is not None:
            register_readouts = logits[:, 1:, :self.num_register_tokens, :]               # (B, 4, R, D)

        # 5. Décodeur vidéo : frames 0..T-2 + actions -> frames 1..T-1
        recon_features = self.decode(features[:, :-1], actions=action_tokens, registers=register_readouts, attention_mask=attention_mask[:, :-1])
        recon_features = recon_features[:, :, self.num_register_tokens:, :]                # (2, 4, 80, 512), sans les registres
        # 6. Loss de reconstruction contre les frames 1..T-1 (en pixels avec Identity, en features avec DINO)
        recon_loss, recon_video, recon_metrics = reconstruction_loss(self.feature_extractor, recon_features, x, features, self.recon_change_threshold)

        if self.perceptual_regularizer is not None:
            # 7. Loss perceptuelle (optionnelle) : features d'un réseau gelé, vraies images vs reconstruites
            with torch.no_grad():
                ground_truth_features = self.perceptual_regularizer(x[:, 1:])
            reconstruction_features = self.perceptual_regularizer(recon_video)
            perceptual_loss, _ = self.perceptual_regularizer.compute_loss(ground_truth_features, None, reconstruction_features)
        else:
            perceptual_loss = 0.0

        # 8. Modèle tactile : (frame t, gants à t, action t -> t+1) -> gants à t+1, pour chaque transition (N = B*(T-1))
        tactile_t, tactile_t_H = tactile[:, :-1].flatten(0, 1), tactile[:, 1:].flatten(0, 1)   # (8, 2, 21, 21), cible
        context = features[:, :-1].flatten(0, 1)                                                 # (8, 80, 512) : features brutes de t
        tactile_prediction = self.predict_tactile(context, tactile_t, action_tokens.flatten(0, 1).to(context.dtype))

        # La loss totale (recon + commit + perceptual + tactile, avec leurs poids) est assemblée dans le module Lightning
        output = dict(recon_loss=recon_loss, perceptual_loss=perceptual_loss, commit_loss=commit_loss, indices=indices,
                      action_tokens=action_tokens, features=features, recon_features=recon_features, recon_video=recon_video)
        output.update(recon_metrics)
        output.update(self.tactile_losses(tactile_prediction, tactile_t, tactile_t_H))
        output["tactile_prediction"] = tactile_prediction
        return output

    def get_latent_actions(self, x):
        '''
        Inférence, à partir de la vidéo seule : les actions latentes, sans décodeur ni toucher.
        arguments:
        x: torch.Tensor, shape (batch_size, seq_len, channels, height, width)
        returns: action_tokens (batch_size, seq_len - 1, D), indices (batch_size, seq_len - 1)
        '''
        features = self.feature_extractor(x)

        logits, readout = self.encode(features)
        readout = readout[:, 1:, :]                                                 # Ignore the first action token, it doesn't represent any transition
        action_tokens, indices, commit_loss = self.vq.quantize(readout)

        return action_tokens, indices

    @torch.no_grad()
    def tactile_with_random_actions(self, features, tactile):
        """The tactile decoder's outputs with action tokens drawn at random from the codebook, like LAMTraining's
        reconstruct_with_random_actions for the video. features (B, T, P, D), tactile (B, T, 2, 21, 21)."""
        B, T = tactile.shape[:2]
        indices = torch.randint(0, self.vq.codebook_size, (B, T - 1), device=tactile.device)
        tokens = self.vq.dequantize(indices).flatten(0, 1).to(features.dtype)
        return self.predict_tactile(features[:, :-1].flatten(0, 1), tactile[:, :-1].flatten(0, 1), tokens)


class ChunkLAM(nn.Module):
    def __init__(self,
                 encoder,
                 decoder,
                 vq,
                 model_dim,
                 patch_size,
                 image_size,
                 channels=3):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.vq = vq

        image_height, image_width = image_size if isinstance(image_size, tuple) else (image_size, image_size)
        patch_height, patch_width = patch_size if isinstance(patch_size, tuple) else (patch_size, patch_size)
        assert image_height % patch_height == 0 and image_width % patch_width == 0, 'Image dimensions must be divisible by the patch size.'

        self.to_image = nn.Sequential(
            nn.Linear(model_dim, channels * patch_height * patch_width),
            Rearrange('b t (nh nw) (p1 p2 c) -> b t c (nh p1) (nw p2)',
                      p1=patch_size, p2=patch_width, c=channels, nh=image_height//patch_height, nw=image_width//patch_width),
        )

    def forward(self, x):
        '''
        arguments:
        x: torch.Tensor, shape (batch_size, seq_len, channels, height, width)
        '''
        logits, readout = self.encode(x)
        readout = readout[:, -1:, :]                                                # Take only the last action token, which will represent the whole chunk
        action_tokens, indices, commit_loss = self.vq.quantize(readout)

        decoder_input = x[:, :1, :, :, :].repeat(1, x.shape[1]-1, 1, 1, 1)            # The decoder only receives the first frame, repeated for the whole chunk
        action_tokens = action_tokens.repeat(1, x.shape[1]-1, 1)                      # The action token is also repeated for the whole chunk

        recon_video = self.decode(decoder_input, action_tokens)                 
        recon_loss = nn.functional.mse_loss(recon_video, x[:, 1:, :, :, :])         # The first frame of x is not used as a target
        
        return recon_loss, commit_loss, recon_video, indices

        
    def encode(self, x):
        return self.encoder(x)
    

    def decode(self, x, actions):
        logits = self.decoder(x, actions)

        reconstruction = self.to_image(logits)
        reconstruction = nn.functional.sigmoid(reconstruction)
     
        return reconstruction


class MultiviewLAM(nn.Module):
    def __init__(self,
                 encoder,
                 decoder,
                 vq,
                 model_dim,
                 patch_size,
                 image_size,
                 channels=3):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.vq = vq

        image_height, image_width = image_size if isinstance(image_size, tuple) else (image_size, image_size)
        patch_height, patch_width = patch_size if isinstance(patch_size, tuple) else (patch_size, patch_size)
        assert image_height % patch_height == 0 and image_width % patch_width == 0, 'Image dimensions must be divisible by the patch size.'

        self.to_image = nn.Sequential(
            nn.Linear(model_dim, channels * patch_height * patch_width),
            Rearrange('b t (nh nw) (p1 p2 c) -> b t c (nh p1) (nw p2)',
                      p1=patch_size, p2=patch_width, c=channels, nh=image_height//patch_height, nw=image_width//patch_width),
        )

    def forward(self, source_view, target_view):
        '''
        arguments:
        source_view: torch.Tensor, shape (batch_size, seq_len, channels, height, width)
        target_view: torch.Tensor, shape (batch_size, seq_len, channels, height, width)
        '''
        logits, readout = self.encode(source_view)
        readout = readout[:, 1:, :]                                                      # Ignore the first action token, it doesn't represent any transition
        action_tokens, indices, commit_loss = self.vq.quantize(readout)

        recon_video = self.decode(target_view[:, :-1, :, :, :], action_tokens)           # Ignore the last frame, since there is no target for it
        recon_loss = nn.functional.mse_loss(recon_video, target_view[:, 1:, :, :, :])    # The first frame of x is not used as a target
        
        return recon_loss, commit_loss, recon_video, indices

        
    def encode(self, x):
        return self.encoder(x)
    

    def decode(self, x, actions):
        logits = self.decoder(x, actions)

        reconstruction = self.to_image(logits)
        reconstruction = nn.functional.sigmoid(reconstruction)
     
        return reconstruction