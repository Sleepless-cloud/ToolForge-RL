# ToolForge-RL Evaluation & Ablation Summary

| Run | ID Pass@1 | OOD Pass@1 | ID Format Err | ID Avg Turns | ID Err Recovery | OOD Err Recovery | BFCL 4-Cat Avg | BFCL Multi-Turn |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ablation_base_to_grpo | 58.0% | 1.0% | 0.0% | 4.45 | 0.0% | 1.0% | - | - |
| ablation_outcome_only | 99.0% | 70.0% | 1.0% | 5.57 | N/A | 56.0% | - | - |
| ablation_ungated_format_ctrl | 97.0% | 75.0% | 0.0% | 4.60 | 100.0% | 66.0% | - | - |
| ablation_unmasked_tool | 96.0% | 49.0% | 0.0% | 4.95 | 100.0% | 8.5% | - | - |
| grpo_main | 100.0% | 67.0% | 0.0% | 4.98 | 100.0% | 58.8% | 74.38% | 36.00% |
| stage0_base | 43.0% | 1.0% | 32.0% | 7.66 | 16.2% | 1.2% | 78.58% | 39.50% |
| stage1_rft_sft | 42.0% | 27.0% | 24.0% | 6.61 | 0.0% | 20.5% | 74.14% | 38.00% |
