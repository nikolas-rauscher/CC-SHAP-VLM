import time
import torch
from transformers import (
    AutoTokenizer, AutoModel, AutoModelForCausalLM, AutoProcessor, 
    LlavaForConditionalGeneration, LlavaNextForConditionalGeneration, 
    AutoConfig, AutoModelForVision2Seq
)

from config import *


def load_models(model_name):
    t1 = time.time()
    
    # Get model configuration
    if model_name not in MODEL_CONFIG:
        raise ValueError(f"Model {model_name} not configured. Available models: {list(MODEL_CONFIG.keys())}")
    
    config = MODEL_CONFIG[model_name]
    model_path = MODELS[model_name]
    
    # Get model class
    model_class_name = config['model_class']
    if model_class_name == 'AutoModel':
        ModelClass = AutoModel
    elif model_class_name == 'LlavaForConditionalGeneration':
        ModelClass = LlavaForConditionalGeneration
    elif model_class_name == 'LlavaNextForConditionalGeneration':
        ModelClass = LlavaNextForConditionalGeneration
    elif model_class_name == 'AutoModelForVision2Seq':
        ModelClass = AutoModelForVision2Seq
    else:
        raise ValueError(f"Unknown model class: {model_class_name}")
    
    # Prepare loading arguments
    load_args = {
        'torch_dtype': torch.half if config['torch_dtype'] == 'half' else torch.float16,
        'trust_remote_code': config['trust_remote_code'],
    }
    
    if config['revision']:
        load_args['revision'] = config['revision']
    
    if config['device_map']:
        load_args['device_map'] = config['device_map']
    else:
        load_args['low_cpu_mem_usage'] = True
    
    # Load model
    with torch.no_grad():
        model = ModelClass.from_pretrained(model_path, **load_args)
        if not config['device_map']:  # Only move to cuda if not using device_map
            model = model.to("cuda")
        
        # Eval mode for mPLUG models
        if "mplug" in model_name:
            model = model.eval()

    # Load tokenizer/processor
    if "mplug" in model_name:
        tokenizer_real = AutoTokenizer.from_pretrained(model_path)
        processor = model.init_processor(tokenizer_real)
        tokenizer = {"tokenizer": tokenizer_real, "processor": processor}
    elif model_name == 'idefics3-8b':
        tokenizer = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    else:
        tokenizer = AutoProcessor.from_pretrained(model_path)
    print(f"Done loading model and tokenizer after {time.time()-t1:.2f}s.")

    return model, tokenizer