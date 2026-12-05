"""Qwen3-VL single-image preprocessing and explicitly scoped LLM LoRA."""
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
from peft import LoraConfig, PeftModel, get_peft_model
from ._support.common import chat


def load_image(row):
    """Use the stored raster that source boxes describe; never auto-rotate from EXIF."""
    with Image.open(row['image']) as source:
        orientation=source.getexif().get(274,1)
        if orientation!=row.get('exif_orientation',1):
            raise ValueError('Image EXIF changed or lacks an explicit preprocessing audit')
        if orientation!=1 and row.get('image_orientation_policy')!='stored_pixels_no_exif':
            raise ValueError('Unaudited rotated image')
        image=Image.new('RGB',source.size)
        image.paste(source.convert('RGB'))
    return image


class SingleImageCollator:
    """Microbatch=1 avoids untested image padding/packing; accumulate gradients instead."""
    def __init__(self, processor, max_length=8192):
        """Keep a fail-fast sequence cap; never truncate image or answer tokens."""
        self.processor=processor
        self.max_length=max_length

    def encode(self, row):
        """Derive the answer boundary from the official template, including expanded image tokens."""
        full=self.processor.apply_chat_template(chat(row),tokenize=False,add_generation_prompt=False)
        prompt=self.processor.apply_chat_template(chat(row,False),tokenize=False,add_generation_prompt=True)
        image=load_image(row)
        batch=self.processor(text=[full],images=[image],return_tensors='pt',padding=False)
        prefix=self.processor(text=[prompt],images=[image],return_tensors='pt',padding=False)
        ids=batch['input_ids']
        boundary=prefix['input_ids'].shape[1]
        if boundary >= ids.shape[1] or not torch.equal(ids[:,:boundary],prefix['input_ids']):
            raise ValueError('Official prompt is not a strict token prefix of full conversation')
        if ids.shape[1]>self.max_length:
            raise ValueError(f"{row['id']}: {ids.shape[1]} tokens exceeds cap {self.max_length}; no truncation performed")
        labels=ids.clone()
        labels[:,:boundary]=-100
        if 'attention_mask' in batch:
            labels[batch['attention_mask']==0]=-100
        batch['labels']=labels
        return batch

    def __call__(self, rows):
        """Enforce the validated single-image microbatch shape."""
        if len(rows)!=1:
            raise ValueError('This baseline supports microbatch=1; use gradient accumulation')
        return self.encode(rows[0])


def load_processor(config):
    """Load a pinned local snapshot and fix the image pixel budget."""
    processor=AutoProcessor.from_pretrained(config['model_path'],local_files_only=True)
    processor.image_processor.size={'shortest_edge':config['min_pixels'], 'longest_edge':config['max_pixels']}
    processor.tokenizer.padding_side='right'
    return processor


def set_training_scope(model, config):
    """Select language-only LoRA or all language weights; vision and merger remain frozen."""
    mode=config.get('training_mode','llm_lora')
    if mode not in ('llm_lora','llm_full'):
        raise ValueError('training_mode must be llm_lora or llm_full')
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if mode=='llm_full':
        for name,parameter in model.named_parameters():
            if name.startswith('model.language_model.') or name.startswith('lm_head.'):
                parameter.requires_grad_(True)
        audit_training_scope(model,mode)
        return model
    targets=[name for name,module in model.named_modules()
             if 'language_model.layers.' in name and isinstance(module,torch.nn.Linear)
             and name.rsplit('.',1)[-1] in ['q_proj','k_proj','v_proj','o_proj']]
    if not targets or any('visual' in name for name in targets):
        raise ValueError('Cannot identify explicit language-only LoRA modules')
    model=get_peft_model(model,LoraConfig(r=config['lora_rank'],lora_alpha=config['lora_alpha'],
                        lora_dropout=config['lora_dropout'],target_modules=targets,bias='none',task_type='CAUSAL_LM'))
    audit_training_scope(model,mode)
    return model


def audit_training_scope(model, mode, gradients=False):
    """Reject visual gradients and accidental omissions in full language fine-tuning."""
    selected={n:p for n,p in model.named_parameters() if p.grad is not None} if gradients else {n:p for n,p in model.named_parameters() if p.requires_grad}
    if not selected:
        raise ValueError('No trainable/gradient-bearing language parameters')
    for name in selected:
        allowed=('lora_' in name and 'language_model.' in name) if mode=='llm_lora' else (name.startswith('model.language_model.') or name.startswith('lm_head.'))
        if not allowed or 'visual' in name:
            raise ValueError(f'Unexpected trainable parameter: {name}')
    if mode=='llm_full' and not gradients:
        if any(not p.requires_grad for n,p in model.named_parameters() if n.startswith('model.language_model.') or n.startswith('lm_head.')):
            raise ValueError('Some full language parameters are frozen')
    return {n:p.numel() for n,p in selected.items()}


def load_model(config):
    """Load the pinned backbone and either continue or initialize language-only LoRA."""
    base=Qwen3VLForConditionalGeneration.from_pretrained(
        config['model_path'],local_files_only=True,dtype=torch.bfloat16,
        attn_implementation=config['attention_implementation'])
    initial_adapter=config.get('initial_adapter_path')
    if initial_adapter:
        if config.get('training_mode','llm_lora')!='llm_lora':
            raise ValueError('An initial adapter is supported only for llm_lora continuation')
        model=PeftModel.from_pretrained(base,initial_adapter,is_trainable=True)
        audit_training_scope(model,'llm_lora')
    else:
        model=set_training_scope(base,config)
    model.config.use_cache=False
    model.enable_input_require_grads()
    return model
