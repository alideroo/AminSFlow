import os
from typing import Any, Callable, List, Union
from pathlib import Path
import numpy as np
import torch

from src import utils
from src.models.fixedbb.generator import IterativeRefinementGenerator, maybe_remove_batch_dim
from src.modules import metrics, noise_schedule, cross_entropy
from src.tasks import TaskLitModule, register_task
from src.utils.config import compose_config as Cfg, merge_config

from omegaconf import DictConfig
from torch import nn
from torch.nn import functional as F
from torchmetrics import CatMetric, MaxMetric, MeanMetric, MinMetric
from tqdm import tqdm
from ikan import KAN
from src.datamodules.datasets.data_utils import Alphabet

log = utils.get_logger(__name__)

def new_arange(x, *size):
    if len(size) == 0:
        size = x.size()
    return torch.arange(size[-1], device=x.device).expand(*size).contiguous()


@register_task('fixedbb/aminsflow_pifold')
class AminSFlow(TaskLitModule):

    _DEFAULT_CFG: DictConfig = Cfg(
        learning=Cfg(
            noise='no_noise',
            use_context=False,
            num_unroll=0,
            use_prior=True,
            use_imbalanced=True,
            use_bernoulli=True,
        ),
        generator=Cfg(
            max_iter=1,
            strategy='denoise',
            noise='full_mask',
            replace_visible_tokens=False,
            temperature=0,
            eval_sc=False,
        ),
        version=Cfg(
            dataset='cath_4.2',
        ),
    )

    def __init__(
        self,
        model: Union[nn.Module, DictConfig],
        alphabet: DictConfig,
        criterion: Union[nn.Module, DictConfig],
        optimizer: DictConfig,
        lr_scheduler: DictConfig = None,
        *,
        learning=_DEFAULT_CFG.learning,
        generator=_DEFAULT_CFG.generator,
        encoder_ckpt=None,
        version=_DEFAULT_CFG.version
    ):
        super().__init__(model, criterion, optimizer, lr_scheduler)

        self.save_hyperparameters(logger=True)

        self.alphabet = Alphabet(**alphabet)
        self.build_model() 
        self.build_generator()
                # if not hasattr(self, 'test_predictions'):
        self.test_predictions = []

        self.flow_steps = self.hparams.generator.get('flow_steps', 25)
        self.hparams.learning.reparam = False
        self.alpha_t = lambda t: 1 + (12.0 * (t ** 2.0)) * ((1 - t) ** 3.0)
        self.beta_t = lambda t: self.alpha_t(t) - 1
        self.noise_schedule = noise_schedule.PredefinedNoiseScheduleDiscrete(
            noise_schedule=self.hparams.generator.flow_schedule,
            timesteps=self.flow_steps
        )
        self.transition_model = noise_schedule.InterpolationTransition(
            x_classes=len(self.alphabet),
        )
        self.token_embeddings = nn.Embedding(len(self.alphabet), 64)
        self.token_embeddings.weight.requires_grad = False

        self.use_context = self.hparams.learning.use_context
        self.alpha = 5.0
        self.balance_factor = 0.01

        self.use_prior = self.hparams.learning.get('use_prior', True)
        self.use_imbalanced = self.hparams.learning.get('use_imbalanced', True)
        self.use_bernoulli = self.hparams.learning.get('use_bernoulli', True)
        log.info(f"[Ablation flags] use_prior={self.use_prior}  "
                 f"use_imbalanced={self.use_imbalanced}  use_bernoulli={self.use_bernoulli}")

        project_root = Path(__file__).resolve().parents[3]
        weights_dir = project_root / "ckpts"
        if encoder_ckpt:
            ckpt_path = project_root / encoder_ckpt
        else:
            relative_path = Path(version) / "lm_design_esm1b_650m_pifold/checkpoints/best.ckpt"
            candidates = [
                weights_dir / "pifold" / f"{version}.ckpt",
                weights_dir / relative_path,
                weights_dir / "Bridge-IF" / "ckpts" / relative_path,
            ]
            ckpt_path = next((path for path in candidates if path.is_file()), None)
        if ckpt_path is not None:
            self.load_encoder_from_ckpt(ckpt_path)
        else:
            log.warning(f"PiFold encoder checkpoint not found for version={version}, skipping. Encoder will use random weights.")
        for param in self.model.encoder.parameters():
            param.requires_grad_(False)

    def setup(self, stage=None) -> None:
        super().setup(stage)

        self.build_criterion()
        self.build_torchmetric()

        if self.stage == 'fit':
            log.info(f'\n{self.model}')

    def build_model(self):
        log.info(f"Instantiating neural model <{self.hparams.model._target_}>")
        self.model = utils.instantiate_from_config(cfg=self.hparams.model, group='model')

    def build_generator(self):
        self.hparams.generator = merge_config(
            default_cfg=self._DEFAULT_CFG.generator,
            override_cfg=self.hparams.generator
        )
        self.generator = IterativeRefinementGenerator(
            alphabet=self.alphabet,
            **self.hparams.generator
        )
        
        log.info(f"Generator config: {self.hparams.generator}")

    def build_criterion(self):
        self.criterion = utils.instantiate_from_config(cfg=self.hparams.criterion) 
        self.criterion.ignore_index = self.alphabet.padding_idx
        self.criterion_ce = cross_entropy.Coord2SeqCrossEntropyLoss(label_smoothing=0.0, ignore_index=1)
        self.criterion_ce.ignore_index = self.alphabet.padding_idx
        
    def build_torchmetric(self):
        self.eval_loss = MeanMetric()
        self.eval_nll_loss = MeanMetric()

        self.val_ppl_best = MinMetric()

        self.acc = MeanMetric()
        self.acc_best = MaxMetric()

        self.acc_median = CatMetric()
        self.acc_median_best = MaxMetric()

    def load_from_ckpt(self, ckpt_path):
        state_dict = torch.load(ckpt_path, map_location='cpu', weights_only=False)['state_dict'] 
        missing, unexpected = self.load_state_dict(state_dict, strict=False)
        print(f"Restored from {ckpt_path} with {len(missing)} missing and {len(unexpected)} unexpected keys")
        if len(missing) > 0:
            print(f"Missing Keys: {missing}")
            print(f"Unexpected Keys: {unexpected}")
    
    def load_encoder_from_ckpt(self, ckpt_path):
        state_dict = torch.load(ckpt_path, map_location='cpu', weights_only=False)['state_dict']

        encoder_state_dict = {k: v for k, v in state_dict.items() if 'encoder' in k}

        missing, unexpected = self.load_state_dict(encoder_state_dict, strict=False)
        print(f"Restored from {ckpt_path} with {len(missing)} missing and {len(unexpected)} unexpected keys")
        if len(missing) > 0:
            print(f"Missing Keys: {missing}")
            print(f"Unexpected Keys: {unexpected}")

    def _load_esmfold(self):
        import esm, torch
        local = Path(__file__).resolve().parents[3] / "ckpts/esmfold_3B_v1.pt"
        if local.exists():
            import torch.hub as hub
            hub_dir = Path(hub.get_dir()) / 'checkpoints'
            hub_dir.mkdir(parents=True, exist_ok=True)
            hub_tgt = hub_dir / 'esmfold_3B_v1.pt'
            if not hub_tgt.exists():
                hub_tgt.symlink_to(local)
        return esm.pretrained.esmfold_v1().eval()

    def on_epoch_start(self) -> None:
        if self.hparams.generator.eval_sc:
            import esm
            log.info(f"Eval structural self-consistency enabled. Loading ESMFold model...")
            self._folding_model = self._load_esmfold()
            self._folding_model = self._folding_model.to(self.device)

    @torch.no_grad()
    def inject_noise(self, tokens, coord_mask, noise=None, sel_mask=None, mask_by_unk=False):
        padding_idx = self.alphabet.padding_idx
        if mask_by_unk:
            mask_idx = self.alphabet.unk_idx
        else:
            mask_idx = self.alphabet.mask_idx

        def _full_mask(target_tokens):
            target_mask = (
                target_tokens.ne(padding_idx)
                & target_tokens.ne(self.alphabet.cls_idx)
                & target_tokens.ne(self.alphabet.eos_idx)
            )
            masked_target_tokens = target_tokens.masked_fill(target_mask, mask_idx)
            return masked_target_tokens

        def _random_mask(target_tokens):
            target_masks = (
                target_tokens.ne(padding_idx) & coord_mask
            )
            target_score = target_tokens.clone().float().uniform_()
            target_score.masked_fill_(~target_masks, 2.0)
            target_length = target_masks.sum(1).float()
            target_length = target_length * target_length.clone().uniform_()
            target_length = target_length + 1

            _, target_rank = target_score.sort(1)
            target_cutoff = new_arange(target_rank) < target_length[:, None].long()
            masked_target_tokens = target_tokens.masked_fill(
                target_cutoff.scatter(1, target_rank, target_cutoff), mask_idx
            )
            return masked_target_tokens 

        def _selected_mask(target_tokens, sel_mask):
            masked_target_tokens = torch.masked_fill(target_tokens, mask=sel_mask, value=mask_idx)
            return masked_target_tokens

        def _adaptive_mask(target_tokens):
            raise NotImplementedError

        noise = noise or self.hparams.noise

        if noise == 'full_mask':
            masked_tokens = _full_mask(tokens)
        elif noise == 'random_mask':
            masked_tokens = _random_mask(tokens)
        elif noise == 'selected_mask':
            masked_tokens = _selected_mask(tokens, sel_mask=sel_mask)
        elif noise == 'no_noise':
            masked_tokens = tokens
        else:
            raise ValueError(f"Noise type ({noise}) not defined.")

        prev_tokens = masked_tokens
        prev_token_mask = prev_tokens.eq(mask_idx) & coord_mask
        return prev_tokens, prev_token_mask

    def sequence_structure_similarity(self, seq, target_seq):
        matches = (seq == target_seq).float()
        
        mask1 = (seq != self.alphabet.padding_idx)
        mask2 = (target_seq != self.alphabet.padding_idx)
        valid_positions = (mask1 & mask2).float()
        
        similarity = (matches.sum(dim=1) / (valid_positions.sum(dim=1) + 1e-6)).unsqueeze(1)
        return similarity
    
    def interpolate_tokens(self, prior_tokens, target_tokens, node_mask):
        flow_time = torch.full((len(prior_tokens), 1), 0.04, device=prior_tokens.device)
        if not self.use_prior:
            valid_mask_full = target_tokens.ne(0) & target_tokens.ne(1) & target_tokens.ne(2)
            rand_tokens = torch.randint(4, 24, target_tokens.shape, device=prior_tokens.device)
            prior_tokens = torch.where(valid_mask_full, rand_tokens, target_tokens)

        with torch.no_grad():
            similarity = self.sequence_structure_similarity(prior_tokens, target_tokens)

        match_indicator = (prior_tokens == target_tokens).float()

        kappa_t = self.kappa(flow_time)
        if self.use_imbalanced:
            target_probability = kappa_t * torch.clamp(1.0 + self.balance_factor * match_indicator, min=0.5)  
        else:
            target_probability = kappa_t.expand_as(match_indicator)

        if self.use_bernoulli:
            target_mask = torch.bernoulli(target_probability).int().to(prior_tokens.device)
        else:
            target_mask = (target_probability >= 0.5).int().to(prior_tokens.device)
        interpolated_tokens = (1 - target_mask) * prior_tokens + target_mask * target_tokens

        assert (prior_tokens.shape == interpolated_tokens.shape)

        flow_state = {
            'flow_time': flow_time,
            'context_weight': target_probability,
            'interpolated_tokens': interpolated_tokens,
            'node_mask': node_mask,
            'target_mask': target_mask,
            'match_indicator': match_indicator
        }
        return flow_state
    def kappa(self,t):
        return t

    def sample_cond_pt(self, p0, p1, t):
        t = t.reshape(-1, 1, 1).to(p0.device)
        
        pt = (1 - self.kappa(t)) * p0 + self.kappa(t) * p1
        pt = pt.to(t.device)
        return self.sample_p(pt)

    def x2prob(self, x):
        x_one_hot = torch.nn.functional.one_hot(x, num_classes=33).to(x.device)
        return x_one_hot.permute(0, 2, 1)

    def sample_p(self, pt):
        batch_size, dict_size, seq_len = pt.shape
        
        pt = pt.permute(0, 2, 1) 
        pt = pt.reshape(-1, dict_size)
        
        _, xt = pt.max(-1)
        return xt.reshape(batch_size, seq_len)

    def align_sequence_tokens(self, init_pred, target_tokens, valid_mask):
        pred_embeds = self.token_embeddings(init_pred) 
        target_embeds = self.token_embeddings(target_tokens)
            
        pred_embeds = pred_embeds * valid_mask.unsqueeze(-1)
        target_embeds = target_embeds * valid_mask.unsqueeze(-1)
            
        pred_features = pred_embeds.sum(dim=1)
        target_features = target_embeds.sum(dim=1)
            
        pred_norm = F.normalize(pred_features, p=2, dim=1)
        target_norm = F.normalize(target_features, p=2, dim=1)
        
        pred_cpu = pred_norm.cpu()
        target_cpu = target_norm.cpu()
        
        cost_matrix = -torch.mm(pred_cpu, target_cpu.t()).detach().numpy() 
        from scipy.optimize import linear_sum_assignment
        pred_perm, target_perm = linear_sum_assignment(cost_matrix)
        
        aligned_pred = init_pred[torch.tensor(pred_perm).to(init_pred.device)]
        
        return aligned_pred

    def step(self, batch, batch_idx):
        coords = batch['coords'] 
        coord_mask = batch['coord_mask']  
        tokens = batch['tokens'] 
        batch_converter = self.alphabet._alphabet.get_batch_converter()

        prev_tokens, prev_token_mask = self.inject_noise(
            tokens, coord_mask, noise=self.hparams.learning.noise)
        batch['prev_tokens'] = prev_tokens
        batch['prev_token_mask'] = label_mask = prev_token_mask        

        encoder_logits, encoder_out = self.model.encoder(batch, return_feats=True)

        encoder_out['feats'] = encoder_out['feats'].detach()

        init_pred = encoder_logits.argmax(-1)
        init_pred = torch.where(batch['coord_mask'], init_pred, batch['prev_tokens'])

        _esm_valid = set('ACDEFGHIKLMNPQRSTVWY')
        def _clean_seq(seq):
            return ''.join(c if c in _esm_valid else 'X' for c in seq)

        seqs = [_clean_seq(s) for s in self.alphabet.decode(tokens, remove_special=True)]
        init_seqs = [_clean_seq(s) for s in self.alphabet.decode(init_pred, remove_special=True)]

        B = len(seqs)
        combined = [('true', s) for s in seqs] + [('pred', s) for s in init_seqs]
        combined_tokens = batch_converter(combined)[-1].to(tokens)
        aligned_tokens     = combined_tokens[:B] 
        aligned_init_pred  = combined_tokens[B:]

        aligned_label_mask = (
            aligned_tokens.ne(1)
            & aligned_tokens.ne(0)
            & aligned_tokens.ne(2)
        )
        encoder_out['aligned_feats'] = torch.zeros(
            aligned_tokens.shape[0], aligned_tokens.shape[1],
            self.hparams.model.encoder.d_model
        ).to(encoder_out['feats'])
        encoder_out['aligned_feats'][aligned_label_mask] = encoder_out['feats'][coord_mask]
        encoder_out['aligned_label_mask'] = aligned_label_mask
        flow_state = self.interpolate_tokens(
            prior_tokens=aligned_init_pred,
            target_tokens=aligned_tokens,
            node_mask=aligned_label_mask
            )
        
        context = aligned_init_pred.clone() if self.use_context else None
        logits = self.model.decoder(
            tokens=flow_state['interpolated_tokens'],
            context_weight=flow_state['context_weight'],
            context=context,
            timesteps=flow_state['flow_time']*100, 
            encoder_out=encoder_out,
        )['logits']

        if isinstance(logits, tuple):
            logits, encoder_logits = logits
            loss, logging_output = self.criterion(
                logits, tokens,
                label_mask=label_mask
            )
            encoder_loss, encoder_logging_output = self.criterion(encoder_logits, tokens, label_mask=label_mask)

            loss = loss + encoder_loss
            logging_output['encoder/nll_loss'] = encoder_logging_output['nll_loss']
            logging_output['encoder/ppl'] = encoder_logging_output['ppl']
        else:
                
                if self.use_imbalanced:
                    pos_weights = 1.0 - self.balance_factor * (1.0 - flow_state['match_indicator'].float())
                    loss, logging_output = self.criterion_ce(
                        logits, aligned_tokens,
                        label_mask=aligned_label_mask,
                        weights=pos_weights,
                    )
                else:
                    loss, logging_output = self.criterion_ce(
                        logits, aligned_tokens,
                        label_mask=aligned_label_mask,
                    )
                weighted_loss = loss
                
        return weighted_loss, logging_output
    
    def training_step(self, batch: Any, batch_idx: int):
        loss, logging_output = self.step(batch, batch_idx)

        self.log('global_step', self.global_step, on_step=True, on_epoch=False, prog_bar=True)
        self.log('lr', self.lrate, on_step=True, on_epoch=False, prog_bar=True) 

        for log_key in logging_output:
            log_value = logging_output[log_key]
            self.log(f"train/{log_key}", log_value, on_step=True, on_epoch=False, prog_bar=True)

        return {"loss": loss}

    def compute_training_CE_loss_and_metrics(self, true, pred, batch_idx):
        pass

    def compute_training_VLB(self, true, pred, node_mask, flow_state, batch_idx):
        bsz = true.shape[0]
        print("kkkkkkkkkkkkkkkkkkkkkkk")
        n_tokens = true.numel()
        if self.criterion.ignore_index is not None:
            n_nonpad_tokens = true.ne(self.criterion.ignore_index).float().sum()
        sample_size = node_mask.sum()

        z_t = flow_state['interpolated_tokens']
        z_T_true = true
        z_T_pred = pred 
        t = flow_state['t_int'] + 1
        true_pX = self.compute_q_zs_given_q_zt(self.alphabet.one_hot(z_t), self.alphabet.one_hot(z_T_true), node_mask, t=t)
        pred_pX = self.compute_p_zs_given_p_zt(self.alphabet.one_hot(z_t), z_T_pred, node_mask, t=t)

        loss = self.criterion(
            masked_pred_X=pred_pX,
            true_X=true_pX,
            label_mask=node_mask
        )

        logging_output = {
            'loss_sum': loss.data,
            'bsz': bsz,
            'sample_size': self.criterion.node_loss.total_samples,
            'sample_ratio': self.criterion.node_loss.total_samples / n_tokens,
            'nonpad_ratio': n_nonpad_tokens / n_tokens
        }
        self.criterion.reset()
        return loss, logging_output

    def on_test_epoch_start(self) -> None:
        self.hparams.noise = 'full_mask'

    def validation_step(self, batch: Any, batch_idx: int):
        loss, logging_output = self.step(batch, batch_idx)

        sample_size = logging_output['sample_size']
        self.eval_loss.update(loss, weight=sample_size)
        self.eval_nll_loss.update(logging_output['nll_loss'], weight=sample_size)

        if self.stage == 'fit':
            pred_outs = self.predict_step(batch, batch_idx)
        return {"loss": loss}

    def on_validation_epoch_end(self):
        log_key = 'test' if self.stage == 'test' else 'val'

        eval_loss = self.eval_loss.compute()

        self.eval_loss.reset()
        eval_nll_loss = self.eval_nll_loss.compute()
        self.eval_nll_loss.reset()
        eval_ppl = torch.exp(eval_nll_loss)

        self.log(f"{log_key}/loss", eval_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log(f"{log_key}/nll_loss", eval_nll_loss, on_step=False, on_epoch=True, prog_bar=True)
        self.log(f"{log_key}/ppl", eval_ppl, on_step=False, on_epoch=True, prog_bar=True)

        if self.stage == 'fit':
            self.val_ppl_best.update(eval_ppl)
            self.log("val/ppl_best", self.val_ppl_best.compute(), on_epoch=True, prog_bar=True)

            self.on_predict_epoch_end()

        super().on_validation_epoch_end()

    def forward(self, batch, return_ids=False):
        tokens = batch['tokens']

        prev_tokens, prev_token_mask = self.inject_noise(
            tokens, batch['coord_mask'],
            noise=self.hparams.generator.noise,
        )
        batch['prev_tokens'] = prev_tokens
        batch['prev_token_mask'] = prev_tokens.eq(self.alphabet.mask_idx)

        output_tokens, output_scores, logits, history = self.sample(
            batch=batch, alphabet=self.alphabet, 
            max_iter=self.flow_steps,
            strategy=self.hparams.generator.strategy,
            replace_visible_tokens=self.hparams.generator.replace_visible_tokens,
            temperature=self.hparams.generator.temperature
        )
        
        if not return_ids:
            return self.alphabet.decode(output_tokens)
        return output_tokens, logits, history
    
    def derivative(self, t):
        return torch.ones_like(t).to(t.device)

    def u(self, t, xt, pred, X):
        return self.forward_u(t, xt, pred)

    def bar_u(self, t, xt, alpha_t, beta_t, pred, X):
       return alpha_t * self.forward_u(t, xt, pred) - beta_t * self.backward_u(t, xt, X)

    def forward_u(self, t, xt, pred):
       dirac_xt = self.x2prob(xt)
       p1t = torch.softmax(pred, dim=-1).permute(0, 2, 1)
       t = self.pad_like_x(t, dirac_xt)
       kappa_coeff = self.derivative(t) / (1 - self.kappa(t))
       kappa_coeff = kappa_coeff.view(-1, 1, 1)
       return kappa_coeff * (p1t - dirac_xt)

    def backward_u(self, t, xt, X):
       dirac_xt = self.x2prob(xt)
       x0 = X.to(X.device)
       p = self.x2prob(x0)

       kappa_coeff = self.derivative(t) / self.kappa(t)
       return kappa_coeff * (dirac_xt - p)

    def pad_like_x(self, x, y):
        return x.reshape(-1, *(1 for _ in range(y.ndim - x.ndim)))
    def sample(self, batch, alphabet=None, 
               max_iter=None, strategy=None, temperature=None, replace_visible_tokens=False, 
               need_attn_weights=False):
        alphabet = alphabet or self.alphabet
        padding_idx = alphabet.padding_idx
        mask_idx = alphabet.mask_idx

        max_iter = max_iter
        strategy = strategy
        temperature = temperature
        encoder_out = self.model.forward_encoder(batch)
        initial_output_tokens, initial_output_scores = self.model.initialize_output_tokens(
            batch, encoder_out=encoder_out)
        batch_converter = alphabet._alphabet.get_batch_converter()
        init_seqs = self.alphabet.decode(initial_output_tokens, remove_special=True)
        initial_output_tokens = batch_converter([('seq', seq) for seq in init_seqs])[-1].to(initial_output_tokens)
               
        aligned_label_mask = (
            initial_output_tokens.ne(1)
            & initial_output_tokens.ne(0)
            & initial_output_tokens.ne(2)
        )
        encoder_out['aligned_feats'] = torch.zeros(initial_output_tokens.shape[0],initial_output_tokens.shape[1],self.hparams.model.encoder.d_model).to(encoder_out['feats'])
        encoder_out['aligned_feats'][aligned_label_mask] = encoder_out['feats'][batch['coord_mask']]
        encoder_out['aligned_label_mask'] = aligned_label_mask
        prev_decoder_out = dict(
            output_tokens=initial_output_tokens,
            output_scores=torch.zeros_like(initial_output_tokens).float(),
            logits=torch.zeros_like(initial_output_tokens).float().unsqueeze(-1).repeat(1,1,33),
            output_masks=None,
            attentions=None,
            step=0,
            max_step=max_iter,
            history=[initial_output_tokens.clone()],
            temperature=temperature,
            pending_mask=torch.full_like(initial_output_tokens, True, dtype=torch.bool)
        )
        context = initial_output_tokens.clone() if self.use_context else None

        if need_attn_weights:
            attns = []

        num_time_points = self.hparams.generator.get('flow_time_points', 30)
        time_grid = torch.linspace(0.01, 1.0, num_time_points)

        for step_index in tqdm(range(1, num_time_points)):
            batch_time = time_grid[step_index - 1] * torch.ones((batch['prev_tokens'].size(0), 1)).type_as(batch['coords'])
            next_tokens, output_scores, logits, new_pending_mask = self.sample_flow_step(
                flow_time=batch_time,
                step_size=time_grid[1] - time_grid[0],
                prev_decoder_out=prev_decoder_out,
                context=context,
                encoder_out=encoder_out,
                argmax_decoding=True
            )
            if replace_visible_tokens:
                visible_token_mask = ~batch['prev_token_mask']
                visible_tokens = batch['prev_tokens'] 
                output_tokens = torch.where(
                    visible_token_mask, visible_tokens, output_tokens)
            if need_attn_weights:
                attns.append(
                    dict(input=maybe_remove_batch_dim(prev_decoder_out['output_tokens']),
                         output=maybe_remove_batch_dim(output_tokens),
                         attn_weights=maybe_remove_batch_dim(decoder_out['attentions']))
                )

            prev_decoder_out.update(
                output_tokens=next_tokens,
                output_scores=output_scores,
                logits=logits,
                step=self.flow_steps - step_index,
                pending_mask=new_pending_mask,
            )
            prev_decoder_out['history'].append(next_tokens)

        decoder_out = prev_decoder_out
        if need_attn_weights:
            return decoder_out['output_tokens'], decoder_out['output_scores'], decoder_out['logits'], attns
        return decoder_out['output_tokens'], decoder_out['output_scores'], decoder_out['logits'], prev_decoder_out['history']

    def sample_flow_step(
        self, flow_time, step_size, prev_decoder_out, context=None,
        encoder_out=None, argmax_decoding=True,
    ):
        current_tokens = prev_decoder_out['output_tokens']
        pending_mask = prev_decoder_out['pending_mask']

        context_weight = 1 - flow_time
        
        pred = self.model.decoder(
            tokens=current_tokens,
            context_weight=context_weight,
            context=context,
            timesteps=flow_time * 100,
            encoder_out=encoder_out
        )['logits']
        scores = torch.softmax(pred, dim=-1)

        if argmax_decoding:
            prediction_scores, predicted_tokens = scores.max(-1)
        else:
            predicted_tokens = torch.distributions.Categorical(logits=pred / 0.1).sample()
            prediction_scores = torch.gather(scores, -1, predicted_tokens.unsqueeze(-1)).squeeze(-1)
        match_indicator = (current_tokens == predicted_tokens).float()  # [B, L]
        field_magnitude = self.derivative(flow_time[0]) / (1 - self.kappa(flow_time[0]))
        if self.use_imbalanced:
            adaptive_magnitude = field_magnitude * torch.clamp(1.0 + self.balance_factor * match_indicator, min=0.5)
        else:
            adaptive_magnitude = field_magnitude * torch.ones_like(match_indicator)
        field_direction = (current_tokens != predicted_tokens)
        p_update = torch.clamp(adaptive_magnitude * step_size, 0.0, 1.0)
        if self.use_bernoulli:
            update_mask = torch.bernoulli(p_update).bool() & field_direction
        else:
            update_mask = (p_update >= 0.5) & field_direction
        next_tokens = torch.where(update_mask, predicted_tokens, current_tokens)
        new_pending_mask = pending_mask

        assert (current_tokens.shape == next_tokens.shape)

        return (
            next_tokens.type_as(current_tokens),
            prediction_scores,
            pred,
            new_pending_mask
        )

    def compute_position_quality(self, tokens, scores, encoder_out):
        entropy = -torch.sum(scores * torch.log(scores + 1e-10), dim=-1)
        max_entropy = torch.log(torch.tensor(scores.size(-1), dtype=torch.float, device=scores.device))
        entropy_quality = 1.0 - entropy / max_entropy
        
        token_emb = self.model.decoder.embed_tokens(tokens)
        struct_emb = encoder_out['aligned_feats']
        
        if token_emb.size(-1) != struct_emb.size(-1):
            token_emb = token_emb[:, :, :struct_emb.size(-1)]
        
        token_emb_norm = token_emb / (torch.norm(token_emb, dim=-1, keepdim=True) + 1e-8)
        struct_emb_norm = struct_emb / (torch.norm(struct_emb, dim=-1, keepdim=True) + 1e-8)
        compatibility = torch.sum(token_emb_norm * struct_emb_norm, dim=-1)
        compatibility = (compatibility + 1) / 2
        
        quality = 0.4 * entropy_quality + 0.6 * compatibility
        
        return quality
    
    def apply_sequence_filtering(self, tokens, encoder_out, mask):
        position_quality = self.compute_position_quality(
            tokens,
            torch.softmax(self.model.decoder(
                tokens=tokens,
                context_weight=torch.zeros(1, 1).to(tokens.device),
                context=None,
                timesteps=torch.zeros(1, 1).to(tokens.device),
                encoder_out=encoder_out,
            )['logits'], dim=-1),
            encoder_out
        )
        
        low_quality_mask = (position_quality < 0.5) & mask
        
        if low_quality_mask.any():
            logits = self.model.decoder(
                tokens=tokens,
                context_weight=torch.zeros(1, 1).to(tokens.device),
                context=None,
                timesteps=torch.zeros(1, 1).to(tokens.device),
                encoder_out=encoder_out,
            )['logits']
            
            improved_tokens = tokens.clone()
            improved_tokens[low_quality_mask] = logits[low_quality_mask].argmax(dim=-1)
            
            return improved_tokens
        
        return tokens

    
    def skeptical_unmasking(self, cur_scores, label_mask, t, rate_schedule, topk_mode='deterministic'):
        if rate_schedule == "linear":
            rate = 1 - (t + 1) / self.flow_steps
        elif rate_schedule == "cosine":
            rate = torch.cos((t + 1) / self.flow_steps * np.pi * 0.5)
        elif rate_schedule == "beta":
            rate = 1 - self.noise_schedule(t_int=t+1)
        else:
            raise NotImplementedError
        
        cutoff_len = (
            label_mask.sum(1, keepdim=True).type_as(cur_scores) * rate
            ).long()
        _scores_for_topk = cur_scores.masked_fill(~label_mask, 1000.0)
        
        if topk_mode.startswith("stochastic"):
            noise_scale = float(topk_mode.replace("stochastic", ""))
            gumbel_noise = -torch.log(-torch.log(torch.rand_like(_scores_for_topk) + 1e-8) + 1e-8)
            _scores = _scores_for_topk + noise_scale * rate * gumbel_noise
        elif topk_mode == "deterministic":
            _scores = _scores_for_topk
            
        sorted_scores = _scores.sort(-1)[0]
        cutoff = sorted_scores.gather(dim=-1, index=cutoff_len) + 1e-10
        
        masking = _scores < cutoff
        
        return masking

    def compute_q_zs_given_q_zt(self, X_t, X_T, node_mask, t):
        bs, n = X_t.shape[:2]
        beta_t = self.noise_schedule(t_int=t)

        Qt = self.transition_model.get_Qt(
            beta_t=beta_t,
            X_T=X_T,
            node_mask=node_mask,
            device='cpu',
        )

        unnormalized_prob_X = X_t.unsqueeze(-2) @ Qt
        unnormalized_prob_X = unnormalized_prob_X.squeeze(-2)
        
        unnormalized_prob_X[torch.sum(unnormalized_prob_X, dim=-1) == 0] = 1e-5
        
        prob_X = unnormalized_prob_X / torch.sum(unnormalized_prob_X, dim=-1, keepdim=True)

        assert ((prob_X.sum(dim=-1) - 1).abs() < 1e-4).all()

        return prob_X

    def compute_p_zs_given_p_zt(self, z_t, pred, node_mask, t):
        p_X_T = F.softmax(pred, dim=-1)
        prob_X = torch.zeros_like(p_X_T)

        for i in range(len(self.alphabet)):
            X_T_i = self.alphabet.one_hot(torch.ones_like(p_X_T[..., 0]).long() * i)
            z_T = X_T_i
            
            prob_X_i = self.compute_q_zs_given_q_zt(z_t, z_T, node_mask, t)
            prob_X += prob_X_i * p_X_T[..., i].unsqueeze(-1)

        assert ((prob_X.sum(dim=-1) - 1).abs() < 1e-4).all()

        return prob_X

    def predict_step(self, batch: Any, batch_idx: int, dataloader_idx: int = 0, log_metrics=True) -> Any:
        coord_mask = batch['coord_mask']
        tokens = batch['tokens']

        pred_tokens, logits, history = self.forward(batch, return_ids=True)
        batch_converter = self.alphabet._alphabet.get_batch_converter()
        seqs = self.alphabet.decode(tokens, remove_special=True)
        tokens = batch_converter([('seq', seq) for seq in seqs])[-1].to(tokens)
               
        coord_mask = (
            tokens.ne(1)
            & tokens.ne(0)
            & tokens.ne(2)
        )
        
        batch['aligned_coords'] = torch.zeros(tokens.shape[0], tokens.shape[1], 4, 3).to(batch['coords'])
        batch['aligned_coords'][coord_mask] = batch['coords'][batch['coord_mask']]

        if log_metrics:
            recovery_acc_per_sample = metrics.accuracy_per_sample(pred_tokens, tokens, mask=coord_mask)
            self.acc_median.update(recovery_acc_per_sample)

            recovery_acc = metrics.accuracy(pred_tokens, tokens, mask=coord_mask)
            self.acc.update(recovery_acc, weight=coord_mask.sum())

        pred_tokens = pred_tokens[:len(tokens)]
        results = {
            'pred_tokens': pred_tokens,
            'names': batch['names'],
            'native': batch['seqs'],
            'recovery': recovery_acc_per_sample,
            'sc_tmscores': np.zeros(pred_tokens.shape[0])
        }

        if self.hparams.generator.eval_sc:
            if not hasattr(self, '_folding_model'):
                log.info(f"Loading ESMFold model...")
                self._folding_model = self._load_esmfold()
                self._folding_model = self._folding_model.to(self.device)
            torch.cuda.empty_cache()
            sc_tmscores, mean_plddt, pdb_results = self.eval_self_consistency(
                pred_tokens, batch['aligned_coords'], mask=tokens.ne(self.alphabet.padding_idx))
            results['sc_tmscores'] = sc_tmscores
            results['mean_plddt'] = mean_plddt
            results['pdb_results'] = pdb_results
        self.test_predictions.append(results)
        return results
    
    def on_predict_epoch_end(self) -> None:
        log_key = 'test' if self.stage == 'test' else 'val'
        if not hasattr(self, 'test_predictions') or not self.test_predictions:
            print("No prediction results found.")
            return
        
        results = self.test_predictions
        if self.stage == 'fit':
            self.test_predictions=[]

        acc = self.acc.compute() * 100
        self.acc.reset()
        self.log(f"{log_key}/acc", acc, on_step=False, on_epoch=True, prog_bar=True)

        acc_median = torch.median(self.acc_median.compute()) * 100
        self.acc_median.reset()
        self.log(f"{log_key}/acc_median", acc_median, on_step=False, on_epoch=True, prog_bar=True)

        if self.stage == 'fit':
            self.acc_best.update(acc)
            self.log(f"{log_key}/acc_best", self.acc_best.compute(), on_epoch=True, prog_bar=True)

            self.acc_median_best.update(acc_median)
            self.log(f"{log_key}/acc_median_best", self.acc_median_best.compute(), on_epoch=True, prog_bar=True)
        else:
            if self.hparams.generator.eval_sc:
                import itertools
                sc_tmscores = list(itertools.chain(*[result['sc_tmscores'] for result in results]))
                mean_plddt = list(itertools.chain(*[result['mean_plddt'] for result in results]))
                self.log(f"{log_key}/sc_tmscores", np.mean(sc_tmscores), on_epoch=True, prog_bar=True)
                self.log(f"{log_key}/mean_plddt", np.mean(mean_plddt), on_epoch=True, prog_bar=True)
            
            self.save_prediction(results, saveto=f'./test_tau{self.hparams.generator.temperature}.fasta')
            

    def save_prediction(self, results, saveto=None):
        save_dict = {}
        if saveto:
            saveto = os.path.abspath(saveto)
            log.info(f"Saving predictions to {saveto}...")
            fp = open(saveto, 'w')
            fp_native = open('./native.fasta', 'w')
        for entry in results:
            for name, prediction, native, recovery, scTM in zip(
                entry['names'],
                self.alphabet.decode(entry['pred_tokens'], remove_special=True),
                entry['native'],
                entry['recovery'],
                entry['sc_tmscores'],
            ):
                save_dict[name] = {
                    'prediction': prediction,
                    'native': native,
                    'recovery': recovery
                }
                if saveto:
                    fp.write(f">name={name} | L={len(prediction)} | AAR={recovery:.2f} | scTM={scTM:.2f}\n")
                    fp.write(f"{prediction}\n\n") 
                    fp_native.write(f">name={name}\n{native}\n\n")
        
        for entry in results:
            pdb_iter = entry.get('pdb_results', [None] * len(entry['names']))
            for name, prediction, native, recovery, scTM, pdb in zip(
                entry['names'],
                self.alphabet.decode(entry['pred_tokens'], remove_special=True),
                entry['native'],
                entry['recovery'],
                entry['sc_tmscores'],
                pdb_iter,
            ):
                save_dict[name] = {
                    'prediction': prediction,
                    'native': native,
                    'recovery': recovery
                }
                if saveto:
                    fp.write(f">name={name} | L={len(prediction)} | AAR={recovery:.2f} | scTM={scTM:.2f}\n")
                    fp.write(f"{prediction}\n\n")
                    fp_native.write(f">name={name}\n{native}\n\n")
                if pdb is not None:
                    pdb_dir = os.path.join(os.getcwd(), 'predicted_pdbs')
                    os.makedirs(pdb_dir, exist_ok=True)
                    with open(os.path.join(pdb_dir, f"{name}.pdb"), "w") as f:
                        f.write(pdb)

        if saveto:
            fp.close()
            fp_native.close()
            
        return save_dict

    def esm_refine(self, pred_ids, only_mask=False):
        if not hasattr(self, 'esm'):
            import esm
            self.esm, self.esm_alphabet = esm.pretrained.esm1b_t33_650M_UR50S()
            self.esm_batcher = self.esm_alphabet.get_batch_converter()
            self.esm.to('cpu')
            self.esm.eval()

        mask = pred_ids.eq(self.alphabet.mask_idx)

        input_ids = pred_ids
        results = self.esm(
            input_ids.to('cpu'),
            repr_layers=[33], 
            return_contacts=False 
        )
        logits = results['logits']
        refined_ids = logits.argmax(-1)
        refined_ids = convert_by_alphabets(refined_ids, self.esm_alphabet, self.alphabet)

        if only_mask:
            refined_ids = torch.where(mask, refined_ids, pred_ids)
            
        return refined_ids


    def eval_self_consistency(self, pred_ids, positions, mask=None):
        pred_seqs = self.alphabet.decode(pred_ids, remove_special=True)
        
        sc_tmscores = []
        pdb_outputs = []
        
        with torch.no_grad():
            output = self._folding_model.infer(sequences=pred_seqs, num_recycles=2)
            
            for i in range(positions.shape[0]):
                pred_seq = pred_seqs[i]
                seqlen = len(pred_seq)
                
                try:
                    orig_coords = positions[i, 1:seqlen+1, :3, :].cpu().numpy()
                    pred_coords = output['positions'][-1, i, :seqlen, :3, :].cpu().numpy()
                    
                    log.info(f"Original coords shape: {orig_coords.shape}, Predicted coords shape: {pred_coords.shape}")
                    
                    if orig_coords.shape[0] != pred_coords.shape[0]:
                        log.warning(f"Shape mismatch for sequence {i}: Expected {orig_coords.shape[0]} but got {pred_coords.shape[0]}")
                    
                        min_len = min(orig_coords.shape[0], pred_coords.shape[0])
                        orig_coords = orig_coords[:min_len]
                        pred_coords = pred_coords[:min_len]
                        adjusted_seq = pred_seq[:min_len]
                        sc_tmscore = 0.0
                    else:
                        adjusted_seq = pred_seq
                    
                        _, sc_tmscore = metrics.calc_tm_score(
                            orig_coords,
                            pred_coords,
                            adjusted_seq, adjusted_seq
                        )
                    
                except Exception as e:
                    log.error(f"Error calculating TM-score for sequence {i}: {e}")
                    sc_tmscore = 0.0
                
                sc_tmscores.append(sc_tmscore)
                
                pdb_output = self._folding_model.infer_pdb(pred_seq)
                pdb_outputs.append(pdb_output)
        
        mean_plddt = output['mean_plddt'].tolist()
        
        return sc_tmscores, mean_plddt, pdb_outputs


def convert_by_alphabets(ids, alphabet1, alphabet2, relpace_unk_to_mask=True):
    sizes = ids.size()
    
    mapped_flat = ids.new_tensor(
        [alphabet2.get_idx(alphabet1.get_tok(ind)) for ind in ids.flatten().tolist()]
    )
    
    if relpace_unk_to_mask:
        mapped_flat[mapped_flat.eq(alphabet2.unk_idx)] = alphabet2.mask_idx
        
    return mapped_flat.reshape(*sizes)