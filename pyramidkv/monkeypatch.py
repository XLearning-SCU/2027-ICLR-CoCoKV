import transformers

from pyramidkv.llama_model import llama_flash_attn2_forward_CoCoKV
from pyramidkv.mistral_model import mistral_flash_attn2_forward_CoCoKV
from pyramidkv.llama_model import prepare_inputs_for_generation_llama_new
from pyramidkv.mistral_model import prepare_inputs_for_generation_mistral_new
from pyramidkv.qwen2_model import (
    QWEN2_KV_INIT_FNS,
    build_qwen2_attn_forward,
    prepare_inputs_for_generation_qwen2_new,
    qwen2_forward_logits_to_keep,
)


def replace_qwen2(method):
    import transformers.models.qwen2.modeling_qwen2 as qwen2_module

    qwen2_module.Qwen2ForCausalLM.forward = qwen2_forward_logits_to_keep
    if method not in QWEN2_KV_INIT_FNS:
        raise ValueError(f"Unknown method: {method} for Qwen2")

    qwen2_forward = build_qwen2_attn_forward(QWEN2_KV_INIT_FNS[method])

    patched_attention_classes = []
    for class_name in ("Qwen2Attention", "Qwen2FlashAttention2", "Qwen2SdpaAttention"):
        attention_cls = getattr(qwen2_module, class_name, None)
        if attention_cls is not None:
            attention_cls.forward = qwen2_forward
            patched_attention_classes.append(class_name)

    print(f"Using {method} for Qwen2 (dense cache path)! patched attention classes: {patched_attention_classes}")
    qwen2_module.Qwen2ForCausalLM.prepare_inputs_for_generation = prepare_inputs_for_generation_qwen2_new


def replace_llama(method, model_name=None):
    if method == "cocokv":
        print("Using CoCoKV!")
        transformers.models.llama.modeling_llama.LlamaFlashAttention2.forward = llama_flash_attn2_forward_CoCoKV
        transformers.models.llama.modeling_llama.LlamaForCausalLM.prepare_inputs_for_generation = prepare_inputs_for_generation_llama_new


def replace_mistral(method):
    if method == "cocokv":
        print("Using CoCoKV!")
        transformers.models.mistral.modeling_mistral.MistralFlashAttention2.forward = mistral_flash_attn2_forward_CoCoKV
        transformers.models.mistral.modeling_mistral.MistralForCausalLM.prepare_inputs_for_generation = prepare_inputs_for_generation_mistral_new
