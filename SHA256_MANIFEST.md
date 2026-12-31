# SHA-256 Artifact Manifest — PolicyGuard-4B

Verified package manifest covering **114** clean source, dataset, adapter, evidence, and audit files (excluding secrets, caches, virtual environments, `.tgz` archive duplicates, and intermediate `release-*` folders).

## Key Provenance & Checkpoint Digests

| Artifact | Size (bytes) | SHA-256 |
|---|---:|---|
| `checkpoints/best_adapter/adapter_config.json` | 10,269 | `87bd5ac5c97c982c87f258bff6a0f236687826aea2fb0146473992df2cce24e6` |
| `checkpoints/best_adapter/adapter_model.safetensors` | 169,907,160 | `972e4b3773aa7aa9e710c9c4de34bf140d19c392da26da4b2eb346b5e50c17c6` |
| `data/dataset_manifest.json` | 4,386 | `029524d27c47ecd5f886bd75ac5ca4629ebdf2beeeb62d9f437c9d5e43c15dbd` |
| `data/dev_val.jsonl` | 2,391,285 | `22613184e4c60f0dca82c61437c90ad3b52a60866f184610049565a08291e718` |
| `data/test_adversarial.jsonl` | 807,297 | `0de1d072f2fb768d6e17e960bce4791f06401f5ef869de80380459afe707a59c` |
| `data/test_counterfactual.jsonl` | 980,985 | `e41b10a4b5a13cac5f4d4a1a18934ab28710830e589b3e0744e27432c8552ae5` |
| `data/test_id.jsonl` | 1,197,163 | `088703f3b7c378680ed6ca271a2b3085a2295302069967103229a844515b046a` |
| `data/test_ood.jsonl` | 1,219,076 | `68757c490a6baadac7b9779255cd2997dad4eff2fc048fcf67527bbf707e25df` |
| `data/train_adaption_upload.jsonl` | 11,513,123 | `dd66c061ab6d6841daab7a6ded3e4b6044b7f9d1c5370c58e20e42bed66fc1e9` |
| `data/train_core.jsonl` | 24,701,369 | `c702c9ff43512e217f2d95f348424d695c2d12211da15ddfb0a1c37aa6730a58` |
| `outputs/autoscientist_summary.json` | 1,170 | `2a3a893a0d5a4854edd6dd7d27bd1b62c4ee3efad128950dbad12a209360e48d` |
| `outputs/eval/comparison.json` | 90,988 | `e9c6c21a83e461af8cf9a68fad05f808c01e4fa1df4a51ed0489af70b77b8b30` |

## Full File Inventory

| Path | Size (bytes) | SHA-256 |
|---|---:|---|
| `.env.example` | 321 | `72f9167b5a30a9e214dbe59fba46d244da68c87cf264ace754938037526e4c50` |
| `.gitattributes` | 127 | `97dcaddb48080be264a436d22e0df806ba0aac568073963018e2183f9c2bbebb` |
| `.github/workflows/ci.yml` | 1,439 | `f6a879a8a8e70968f54d63f93fa7ebe6fb08331e0cca1d11d5b37e578257d6e0` |
| `.gitignore` | 239 | `a5591f93609dc024511f5d9ce6a587303cbb879984816a149e7170cd4d92d52d` |
| `AGENT_HANDOFF.md` | 4,505 | `e6af0f511ddaf24f9457487600021ab9cb376d14638d0ca13b320821be3e5ad2` |
| `BENCHMARK_REPORT.md` | 11,333 | `0be0fc9d8b102f2929870fffaa95931345d088b29956c099268019343fe69551` |
| `BUG_FIX_REPORT.md` | 10,779 | `3b7eb22240e4c9d61911927eb28f157d6e12f8aa6424cbec3589c30dda5236fb` |
| `ENVIRONMENT_SPEC.md` | 2,657 | `c9912bd856d6903219b276c57208e5dc5228eca74c6a42cb24d923f2d323e4ff` |
| `FULL_AUDIT_REPORT.md` | 12,649 | `1ba349a3f64afaeb02215ca21e99fbeda9e0a74d4c03c73ada2b9a3d57fc1b41` |
| `HACKATHON_COMPLIANCE.md` | 10,281 | `25e316c3c014bdce91b3bd59f89e8c1930fc3ca3446e204839936432d0e89cd3` |
| `LICENSE` | 11,358 | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` |
| `README.md` | 14,184 | `addc1a67e11ba6bbd000c0aa9eb1394bc0c948dba3efb98887640342c43e9243` |
| `SUBMISSION_CHECKLIST.md` | 3,569 | `e789b95bbf4aaa8e610d95e25da20a76e9258ca272eb84bf8452bc7b6adb7ec5` |
| `TEST_RESULTS.md` | 5,979 | `66a117b88bbb3c110c2f214b91ba2b72bc944f5b8ef6203b3fcd930242553263` |
| `assets/visualize_decisions_by_domain_language.png` | 233,287 | `54b4b0103b6846547793f12b3b4dedaa7d451f91a3cdeb4cadbe0baa380bba85` |
| `checkpoints/best_adapter/adapter_config.json` | 10,269 | `87bd5ac5c97c982c87f258bff6a0f236687826aea2fb0146473992df2cce24e6` |
| `checkpoints/best_adapter/adapter_model.safetensors` | 169,907,160 | `972e4b3773aa7aa9e710c9c4de34bf140d19c392da26da4b2eb346b5e50c17c6` |
| `checkpoints/best_adapter/chat_template.jinja` | 7,651 | `2424952d53b6b63c3aee1d9a7aad3c32b7def9fee6c27b5def9dea86f607dc7a` |
| `checkpoints/best_adapter/special_tokens_map.json` | 325 | `b29440bc6626015f7fa12f476d4dc197bb55ae3a17b1b736d436166746708c10` |
| `checkpoints/best_adapter/tokenizer.json` | 19,989,325 | `06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523` |
| `checkpoints/best_adapter/tokenizer_config.json` | 1,192 | `00c0a0c2700bb5f6b600311294743cfe0a0f76afbe14458241340da426e935e2` |
| `data/dataset_manifest.json` | 4,386 | `029524d27c47ecd5f886bd75ac5ca4629ebdf2beeeb62d9f437c9d5e43c15dbd` |
| `data/dev_val.jsonl` | 2,391,285 | `22613184e4c60f0dca82c61437c90ad3b52a60866f184610049565a08291e718` |
| `data/test_adversarial.jsonl` | 807,297 | `0de1d072f2fb768d6e17e960bce4791f06401f5ef869de80380459afe707a59c` |
| `data/test_counterfactual.jsonl` | 980,985 | `e41b10a4b5a13cac5f4d4a1a18934ab28710830e589b3e0744e27432c8552ae5` |
| `data/test_id.jsonl` | 1,197,163 | `088703f3b7c378680ed6ca271a2b3085a2295302069967103229a844515b046a` |
| `data/test_ood.jsonl` | 1,219,076 | `68757c490a6baadac7b9779255cd2997dad4eff2fc048fcf67527bbf707e25df` |
| `data/train_adaption_upload.jsonl` | 11,513,123 | `dd66c061ab6d6841daab7a6ded3e4b6044b7f9d1c5370c58e20e42bed66fc1e9` |
| `data/train_core.jsonl` | 24,701,369 | `c702c9ff43512e217f2d95f348424d695c2d12211da15ddfb0a1c37aa6730a58` |
| `demo/index.html` | 53,381 | `f76522bd0210f4a9424553a1d324155ded7b9ccf6fac4440aafa63b176075a6a` |
| `docs/ARCHITECTURE.md` | 10,161 | `0e0ee5f291313955f1ba4e2be266cb448bb57caa36c81fc5a0a1694f8d7fa160` |
| `docs/FEATURE_PRIORITIZATION.md` | 7,143 | `2ce5cfa9790990a5a803129e8b5f894ff95a335b1c4e2c0bb3b47937fe3f925c` |
| `docs/REQUIREMENTS_TRACEABILITY.md` | 4,280 | `8a5fe8145668fa109c34015e7367aaab565067ae5be23f13833c7120fd38f80a` |
| `docs/RESEARCH_AND_COMPETITIVE_ANALYSIS.md` | 4,945 | `391d6107eecc613dc64264ed14d82efc67a50de60fc1ade6705332776ec7795d` |
| `docs/SUBMISSION_KIT.md` | 8,025 | `af919456084624ef853fd0589f4febf155be1225f80b9c52cf2897a4f32aa9a2` |
| `model_cards/HF_DATASET_README.md` | 3,819 | `7eafd296b2fa10c09103ce973eb8e2051dbeb722274e2a78af1ece5e4d630be5` |
| `model_cards/HUGGINGFACE_README.md` | 1,586 | `fbf0d297d326313b78eb74dd56e3256d3e554e10c195fffefa2b8da5065cd7e4` |
| `model_cards/KAGGLE_README.md` | 3,027 | `54740f7df17f21508a2e84c9229bda103ac3320cc1a5d61840979dd25a5660c3` |
| `notebooks/kaggle_t4_reproducible_eval.ipynb` | 8,223 | `024366b18ca4be3e177edbf7f9b1215e9450d6c3b37473a851b584a29dbea3f1` |
| `outputs/adaption_dataset.json` | 255 | `a432ce6f9e7a3eedd6996c9702541d3ef9d2bf1d6e6a6b7c7d114701cd7be784` |
| `outputs/autoscientist_evidence/README.md` | 5,101 | `e8f1f4eda00a8bf8fccb8ac6c6c63edbe75b49c606ccafc42e94603fa6fe847c` |
| `outputs/autoscientist_evidence/adapter_provenance.json` | 155 | `f0d4f3d259bce6c67540950b60e4e7b0cf3e26be8e472f198c7224180ae733d2` |
| `outputs/autoscientist_evidence/trainer_state.json` | 20,924 | `4e8387a4eaccc3f40fbbb033d17a117bd0182803e87fe40095abe8d9b0022801` |
| `outputs/autoscientist_evidence/visualize_decision_distribution.png` | 143,997 | `e0eb644392d9b56a743f63ab2a6fd3375fcbd2529ccf5cd33666015b6a88bc27` |
| `outputs/autoscientist_run.json` | 387 | `8cb378b8252d7341b03b52b0d6b66f848e4f9069cd340e31388e21aad611239b` |
| `outputs/autoscientist_summary.json` | 1,170 | `2a3a893a0d5a4854edd6dd7d27bd1b62c4ee3efad128950dbad12a209360e48d` |
| `outputs/eval/__huggingface_repos__.json` | 345 | `c7eb1eaee397c474b0d927a58dd1856c8f589ac15403c609b05dbc5924a7e2b1` |
| `outputs/eval/base_three_shot_counterfactual_summary.json` | 6,769 | `d3eeb2e0af16842655363e3823a7489924974ad8706d81edbc042efbea61c40a` |
| `outputs/eval/base_three_shot_counterfactual_summary.md` | 438 | `c2854eaec41dc73b0f879beb0c75d86bff5b18bd9536409463c0e2353514b1ae` |
| `outputs/eval/base_three_shot_metadata.json` | 595 | `2143ea86ae5533bfb31106251be05a2fa416f034bc26578bea00f1cd3d80a1ce` |
| `outputs/eval/base_three_shot_summary.json` | 2,480 | `9e2acc6e888c4d0761dc85d034324ed484aeccdf1fc6ddfa6c48b562def73b85  ` |
| `outputs/eval/base_three_shot_summary.md` | 599 | `b8412bba576047a4a93b8192948687dc241a2e7ca5b6146869b99508a10ada9a` |
| `outputs/eval/base_three_shot_test_adversarial_preds.jsonl` | 126,674 | `879a26c58f7aca5d44b264b84c9e694a38a61705ed6dee4274cb31ca1538f762` |
| `outputs/eval/base_three_shot_test_counterfactual_preds.jsonl` | 156,660 | `01c5e27f991633472b246add45a894543292d7a0e6216ed9bc2c14656c1542a3` |
| `outputs/eval/base_three_shot_test_id_preds.jsonl` | 191,571 | `8f85d5c7eea2049e55948604ab3f0cb067f04a4a30aa5b94943d8cdaa868532a` |
| `outputs/eval/base_three_shot_test_ood_preds.jsonl` | 194,957 | `2c082f5206c9cd882a35f610817ff5305c9a52ad0b51331d8f813dc8e4f7cae8` |
| `outputs/eval/base_zero_shot_counterfactual_summary.json` | 6,705 | `ee5c41d90d0dcaec5b59b14525f6775df792a0bfe50325c02ac080e85e7ee504` |
| `outputs/eval/base_zero_shot_counterfactual_summary.md` | 432 | `7193ff8f41ab2f26c275a8de2e7c5b54a6c6d1feccb1e17c0910c58a29285172` |
| `outputs/eval/base_zero_shot_metadata.json` | 594 | `67f6bdc91706047d3e645dd1751ffce80f0f52b8bf08c7937f7788951bbe5e57` |
| `outputs/eval/base_zero_shot_summary.json` | 2,461 | `e69202d4ca79ded8e8e4a8b179075153903b7e7ac656b8fa1159cd1b8824fdef` |
| `outputs/eval/base_zero_shot_summary.md` | 592 | `80b1b2c3cc5065b3e52bf6232a97466edb18592f9f339fd7bd6c654251b067b6` |
| `outputs/eval/base_zero_shot_test_adversarial_preds.jsonl` | 143,436 | `261b070c3874b7d36dcc69cb59d3384fa97a39e8fd54a5f5f8b9384647136af9` |
| `outputs/eval/base_zero_shot_test_counterfactual_preds.jsonl` | 175,530 | `3bc86a0025cfae1f1a20145a5cb2622e804441fca4fafc0c1ad0522e5d928a9e` |
| `outputs/eval/base_zero_shot_test_id_preds.jsonl` | 212,758 | `61cff2bcc5769cc20fdd71040ea946cfaf4444fbad736ab7aabd1b76bb0f653e` |
| `outputs/eval/base_zero_shot_test_ood_preds.jsonl` | 213,871 | `e07a124a72160d1192c8be44ee87a5181a5544856d346e5631fe242ece690f0c` |
| `outputs/eval/comparison.json` | 90,988 | `e9c6c21a83e461af8cf9a68fad05f808c01e4fa1df4a51ed0489af70b77b8b30` |
| `outputs/eval/comparison.md` | 4,212 | `f9df8cec2c24837f0c72bcaa0d427ea33d52e22324d10d13aa5d2ab421ba14bb` |
| `outputs/eval/environment.txt` | 17,671 | `ad0fb7549f4b24a0c8b0f6546a08d466b2e1e98686e0b959fd9f04d860af7a0c` |
| `outputs/eval/environment_base_three_shot.txt` | 17,671 | `ad0fb7549f4b24a0c8b0f6546a08d466b2e1e98686e0b959fd9f04d860af7a0c` |
| `outputs/eval/environment_base_zero_shot.txt` | 17,671 | `ad0fb7549f4b24a0c8b0f6546a08d466b2e1e98686e0b959fd9f04d860af7a0c` |
| `outputs/eval/environment_tuned.txt` | 17,671 | `ad0fb7549f4b24a0c8b0f6546a08d466b2e1e98686e0b959fd9f04d860af7a0c` |
| `outputs/eval/tuned_counterfactual_summary.json` | 6,689 | `f53d53ef7c0ba2a2cbf93038585917d36ba87cc157f576ad52bcefe02784d95b` |
| `outputs/eval/tuned_counterfactual_summary.md` | 438 | `d6d2e87827c226461c6fba3289ee773afca717b819925d6d0081f43a27fb2f9f` |
| `outputs/eval/tuned_metadata.json` | 743 | `b0b3d1a926af4357fda3b049c3af451b76c5c5fbb75199e3e0170f0bdff1bb55` |
| `outputs/eval/tuned_summary.json` | 2,473 | `a498e22990bf71f220f486848cd06d7cd187e465ccfb401d1fac2956d4097222` |
| `outputs/eval/tuned_summary.md` | 598 | `942a476d0185775738b5d93c3f96a3a457db8e28d5c4eeb1a3b95e0c399d1f14` |
| `outputs/eval/tuned_test_adversarial_preds.jsonl` | 131,868 | `e4e89b29f7d5e5a8eb7ebd3fd91c12a7d96b47fa44a4ba77eebb967fa16f7eba` |
| `outputs/eval/tuned_test_counterfactual_preds.jsonl` | 168,963 | `27e19fc20b1ff10849d99759dab364e99052f23869b6e918eb0510829b9e8c91` |
| `outputs/eval/tuned_test_id_preds.jsonl` | 220,303 | `e781b080259fc97d2c49e5592c84ad9630007710178a46aa4577d0786470321e` |
| `outputs/eval/tuned_test_ood_preds.jsonl` | 215,573 | `465eeeb676c00b8317d3dff63e811b9acb9cd705ac93ceba5ebbf9169d53dd36` |
| `outputs/run-10dedf679fc4a93b066f263b6fe1ce511336187e5722ac28abb6268a1dd2a6c1.json` | 387 | `8cb378b8252d7341b03b52b0d6b66f848e4f9069cd340e31388e21aad611239b` |
| `pyproject.toml` | 1,130 | `628aa5e5523873cf264387103d3abe0ce148a0cce9478baa6f0e7213fd76ab9d` |
| `requirements-lock.txt` | 1,128 | `a8f8b4d0afc0edc72dfaf179623d922c2b1dd875c78b06c07f192ef8e57b5629` |
| `scripts/extract_adapter.py` | 6,507 | `5ad237e7708ec1afe21246819d51ff24860a903c1d9ae64affc75ebfefbd7883` |
| `scripts/publish_hf_and_kaggle.py` | 15,287 | `d734b4365919d6b16b0ef2017facdb9687aa707dc361e4fb8f1b02e722dcd442` |
| `src/__init__.py` | 30 | `43609e88c6d765c1867a5b1913b473608bd7bed1f526cfb29f7dc4a8e9c4095e` |
| `src/adaption_pipeline/__init__.py` | 70 | `7c5e25f04e5fedc7dea42f49f41704a2bdf042cdc86f7cc511df6c2ede86d56d` |
| `src/adaption_pipeline/run_autoscientist.py` | 13,238 | `f6198f5e5c875e6ca901435a5d86d675033e06d525996f1bcca6ccdea0fc8cae` |
| `src/adaption_pipeline/upload_and_adapt.py` | 12,595 | `80e08a0c2bc58506167f53308563aa7fdac2a583c93b115ea63affe19af3ffb7` |
| `src/data_gen/__init__.py` | 67 | `2b876667300681eb5fe2c607464a28fc54274825ce454a21f087ee6e25c4d477` |
| `src/data_gen/attacks.py` | 8,328 | `4aea5bad8f27ca9ccbf57643a4ad0a33eabe6a3ea78c068a5722776103fd4310` |
| `src/data_gen/counterfactual_gen.py` | 21,359 | `71337e2f5c1981bf98e6a377c2de1000d9075fb9ce6c5ae0ecf1b53c12e2dd3f` |
| `src/data_gen/domains.py` | 30,279 | `8fa8c3e2a3c887981b8f20c4d7096492127a3fd3270b47e47fdc215eaad1af78` |
| `src/data_gen/generate_dataset.py` | 27,462 | `497a284e88ac13a6a35ea880ab605fc541da93e8a68835a8af6b84d8c6cfe6c1` |
| `src/eval/__init__.py` | 59 | `8be7e6188574576c8f16f1822ac9fe2d625c1409ac901c4c6cefd763d397fc13` |
| `src/eval/compare.py` | 15,289 | `4f2cdece9d20721b609842809aae83118795a486d79761512d0787fc961e0b1e` |
| `src/eval/counterfactual.py` | 9,415 | `cd5e343d0bd37c6bedf2dac1795da4592445008bce1be333a855b2b31af1e765` |
| `src/eval/run_benchmark.py` | 19,976 | `0dddc9115e7137a542f1c8bfe76b17001140080b1fe3ef92920a81344749591b` |
| `src/eval/scorer.py` | 17,730 | `9827372cf897f1f77df43319e5820fc7c75f086f47fea4b28abc284fbabb9715` |
| `src/inference/__init__.py` | 64 | `5143b30ce20bca271bd4d3e085135b57f48d6d692b6833d72883fae37a6748d5` |
| `src/inference/gateway_api.py` | 7,664 | `188e4589e56c385e8fc30309c0a05d4851a3b9ac548e67a5dc7b7a1b72d6aa11` |
| `src/inference/loader.py` | 13,509 | `ab397d32a0222c71c10dc1c6d55516e45dbfdb20c398e74371d8c4e62e0c6f54` |
| `src/oracle.py` | 11,690 | `cedcd456df905fc59a0248fe1cf7ee2ea542ea8758bac3ae553726aa4c593542` |
| `src/schema.py` | 6,448 | `e1bcd64b9873197d471b6e9f0731888e163efb45e9e00236df38e14481588a8d` |
| `tests/__init__.py` | 37 | `8260e04b1f449fe48cd6e21294b5637199416ffefe3d13ec61b9334f593fa5d8` |
| `tests/test_gateway.py` | 9,293 | `4824d724e8f00fc5ebbf2c1810e0de52da3cf4f66b32ad7d65c96c04ab207f44` |
| `tests/test_loader.py` | 11,951 | `ae76ba913c704af041771adf7b3687f94a77f5f0ec30e6d43f8ded6fdc9a3ead` |
| `tests/test_oracle.py` | 12,358 | `2ab6546b300eed415c68122f39df367df990c2aa4b2489b5b6cf587dab2a5418` |
| `tests/test_package.py` | 3,040 | `2f4adbfe2f1f7d2bbac7b8d98ecfe29facc6e9e6d3b30a8512c76a455ac4537b` |
| `tests/test_pipeline.py` | 16,275 | `e531738907df1be94d8faece066153308f98703ac07a3398a283f6ff11a526e0` |
| `tests/test_release.py` | 10,366 | `b0a4428e58aa7af91225689eb73fd58003c172b0d57cba1523c9c5b749c74e05` |
| `tests/test_scorer.py` | 13,325 | `58a5662a77de0d06d1db971ebd208dd776ba6982fe390af151c894a1c9e3b1e9` |
| `tests/test_security_and_regressions.py` | 14,295 | `73507030bf224f91ef73c8bad5d58f7b55e0f3bc933259a26da704dc6ef8301b` |
| `tests/test_workflow.py` | 9,644 | `bb1b823776fdbaa01b6311674048366923e69437e077f63110cad1ad5fb7e7d2` |
