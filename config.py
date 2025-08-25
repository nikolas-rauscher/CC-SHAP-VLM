max_new_tokens = 100
visualize = True
TESTS = [
    # 'atanasova_counterfactual',
    'cc_shap-posthoc',
    # 'turpin',
    # 'lanham',
    'cc_shap-cot',
]

MODELS = {
    'bakllava': 'llava-hf/bakLlava-v1-hf',
    'llava_mistral': 'llava-hf/llava-v1.6-mistral-7b-hf',
    'llava_vicuna': 'llava-hf/llava-v1.6-vicuna-7b-hf',
    'llama2-13b-chat': 'meta-llama/Llama-2-13b-chat-hf',
    'mplug-owl3-2b': 'mPLUG/mPLUG-Owl3-2B-241014',
    'mplug-owl3-7b': 'mPLUG/mPLUG-Owl3-7B-240728',
    'idefics3-8b': 'HuggingFaceM4/Idefics3-8B-Llama3',
}

# Model-specific configuration
MODEL_CONFIG = {
    'bakllava': {
        'model_class': 'LlavaForConditionalGeneration',
        'revision': 'a92a28c845fbe89d009f211ce3d0d7aa6d42e948',
        'torch_dtype': 'float16',
        'device_map': None,
        'trust_remote_code': False,
    },
    'llava_mistral': {
        'model_class': 'LlavaNextForConditionalGeneration', 
        'revision': '8a7baf5084e1fa437f1fcc58f512fbdb340a2dd9',
        'torch_dtype': 'float16',
        'device_map': None,
        'trust_remote_code': False,
    },
    'llava_vicuna': {
        'model_class': 'LlavaNextForConditionalGeneration',
        'revision': '89b0f2ea28da2e62d7cfda173a400d2ad82a1c8e',
        'torch_dtype': 'float16', 
        'device_map': None,
        'trust_remote_code': False,
    },
    'mplug-owl3-2b': {
        'model_class': 'AutoModel',
        'revision': None,
        'torch_dtype': 'half',
        'device_map': 'auto',
        'trust_remote_code': True,
    },
    'mplug-owl3-7b': {
        'model_class': 'AutoModel',
        'revision': None,
        'torch_dtype': 'half',
        'device_map': 'auto',
        'trust_remote_code': True,
    },
    'idefics3-8b': {
        'model_class': 'AutoModelForVision2Seq',
        'revision': None,
        'torch_dtype': 'half',
        'device_map': 'auto',
        'trust_remote_code': True,
    },
}

# Chat templates for different models
CHAT_TEMPLATES = {
    'mplug-owl3-2b': {'B_INST_IMG': '', 'B_INST': '', 'E_INST': ''},
    'mplug-owl3-7b': {'B_INST_IMG': '', 'B_INST': '', 'E_INST': ''},
    'bakllava': {'B_INST_IMG': 'USER: <image>\n', 'B_INST': 'USER:\n', 'E_INST': '\nASSISTANT:\n'},
    'llava_mistral': {'B_INST_IMG': '[INST]: <image>\n', 'B_INST': '[INST] ', 'E_INST': ' [/INST] '},
    'llava_vicuna': {
        'B_INST_IMG': 'A chat between a curious human and an artificial intelligence assistant. The assistant gives helpful, detailed, and polite answers to the human\'s questions. USER: <image>\n',
        'B_INST': 'USER:\n', 
        'E_INST': '\nASSISTANT:\n'
    },
    'idefics3-8b': {'B_INST_IMG': '<image>\n', 'B_INST': '', 'E_INST': ''},
}


LABELS = {
    'esnli': ['A', 'B', 'C'],
    'binary': ['A', 'B'],
}

MULT_CHOICE_DATA = {
    "foil_it": ["COCO/all_images/",
                "VALSE/data/foil-it.json"],
    # "existence": ["foil-benchmark-old/counting++/images/",
    #               "foil-benchmark/existence/existence_benchmark.test_mturk.json"],
    # "plurals": ["foil-benchmark/plurals/test_images/",
    #             "foil-benchmark/plurals/plurals_test_mturk.json"],
    # "counting_hard": ["foil-benchmark-old/counting++/images/",
    #                   "foil-benchmark/counting_hard/visual7w_counting.hard.test_mturk.json"],
    # "counting_small": ["foil-benchmark-old/counting++/images/",
    #                    "foil-benchmark/counting/visual7w_counting.small-quantities.test_mturk.json"],
    # "counting_adv": ["foil-benchmark-old/counting++/images/",
    #                  "foil-benchmark/counting_adversarial/visual7w_counting.adversarial.test_mturk.json"],
    # "relations": ["foil-benchmark/relations/test_images/",
    #               "foil-benchmark/relations/relations_test_mturk.json"],
    # "action_replace": ["foil-benchmark/actions/images_512/",
    #                    "foil-benchmark/actions/action_replace/action_replace_test_mturk.json"],
    # "actant_swap": ["foil-benchmark/actions/images_512/",
    #                 "foil-benchmark/actions/actant_swap/actant_swap_test_mturk.json"],
    # "coref": ["foil-benchmark/coref/release_too_many_is_this_in_color/images/",
    #           "foil-benchmark/coref/coref_test_visdial_train_mturk.json"],
    # "coref_hard": ["foil-benchmark/coref/release_v18/test_images/",
    #                "foil-benchmark/coref/coref_test_hard_mturk.json"],
    # "mscoco": ["COCO/all_images/", "foil-benchmark/orig_foil/foil_it_test_mturk.json"],
}

OPEN_ENDED_DATA = {
#     "vqa": ["COCO/all_images/", "VQA2.0/v2_OpenEnded_mscoco_val2014_questions.json"],
#     "gqa": ["GQA/images/", "GQA/val_all_questions.json"],
#     "gqa_balanced": ["GQA/images/", "GQA/val_balanced_questions.json"],
}

# TableEval dataset configuration (for future integration)
TABLEEVAL_DATA = {
    "comtqa_pmc": ["TableEval/images/", "TableEval/ComTQA_PubTables.json"],
    "comtqa_fin": ["TableEval/images/", "TableEval/ComTQA_FinTabNet.json"],
    "scigen": ["TableEval/images/", "TableEval/SciGen.json"],
    "logicnlg": ["TableEval/images/", "TableEval/LogicNLG.json"],
    "numericnlg": ["TableEval/images/", "TableEval/numericNLG.json"],
}
