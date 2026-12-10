# Architecture breadth: Transmuter, candle, mistral.rs and Bumblebee

This table compares the model architectures that Transmuter runs with the architectures of three other engines. It has one row for each architecture family, not for each checkpoint.

## Sources and versions

| Engine | Version | Commit | Source of the list |
|---|---|---|---|
| Transmuter | branch `bench-compare-mac` | `fd53a68e24227fe7c32fb6c10251d93367c2a65d` | `guides/tested_models.md`, `bench/coverage/tested_models.json`, `bench/coverage/end_to_end.json`, `test/` |
| candle | 0.11.0 (newest tag, 2026-06-26) | `31f35b147389700ed2a178ee66a91c3cc25cc80d` | `candle-transformers/src/models/` |
| candle main | 2026-12-03 | `27c71477232e245c413d7f8d8ce8d466d97fe5a5` | GitHub tree API, compared with 0.11.0 |
| mistral.rs | 0.9.5 (newest release) | `465191d0b0a7e2432d327b0de06204ab3f94d3a2` | `NormalLoaderType`, `MultimodalLoaderType`, `EmbeddingLoaderType`, `SpeechLoaderType`, `DiffusionLoaderType` in `mistralrs-core/src` |
| Bumblebee | 0.8.0 (newest release, 2026-09-22) | `9bb36116d1b25c8e25d796fc4a003e64ad5db295` | `@transformers_class_to_model` in `lib/bumblebee.ex` |

## Rules

- "yes" for candle means that a file or module in `candle-transformers/src/models/` implements the architecture.
- "yes" for mistral.rs means that one of the five loader enums has an entry for the architecture. These five enums are the full list of models that mistral.rs loads. The GGUF architectures (Llama, Mistral3, Phi2, Phi3, Qwen2, Qwen3, Qwen3MoE, Starcoder2) are a subset of `NormalLoaderType`. Parts such as `vision_models/clip.rs`, `vision_models/siglip.rs` and `diffusion_models/t5` are vision towers or text encoders inside other models. They are not loadable models, so they do not count.
- "yes" for Bumblebee means that the HF class is a key of `@transformers_class_to_model` at v0.8.0.
- "yes" means that the engine has code for the class of the checkpoint that Transmuter tested. It does not mean that somebody ran the engine on that checkpoint.
- "no" means that I searched the source and did not find the architecture.
- For Transmuter, "end to end" means that `tested_models.md` has an end-to-end entry or that a test in `test/` runs a pipeline against a reference. "Tensors only" means that only the tensor comparison with ONNX Runtime (ORT) exists. "Not in tested_models.md" marks a model that only a test covers.
- I took the HF `architectures` and `model_type` of each tested repository from its `config.json` on the Hub (2026-12-09). "By name" marks a row with no such config: the ONNX Model Zoo files, LaMa, SD-Turbo, buffalo_l, Parakeet, Piper and Silero.
- These configs moved some checkpoints to other rows:
  - Falcon3 1B and Baguettotron are `LlamaForCausalLM`.
  - Phi-4-mini is `Phi3ForCausalLM`.
  - DeepSeek-R1-Distill-Qwen is `Qwen2ForCausalLM`.
  - MobileLLM-R1 is `Llama4ForCausalLM`.
  - LFM2-8B-A1B is `Lfm2MoeForCausalLM`.
  - dino-vits16 is `ViTModel`.
- No cell is "not checked" or "quantized only". All four sources are local or on GitHub, so I could check each cell. Each family that has a quantized candle file also has a full-precision file.

## Table

### Language models

| Architecture | Task | Transmuter | candle 0.11.0 | mistral.rs 0.9.5 | Bumblebee 0.8.0 |
|---|---|---|---|---|---|
| Llama (`LlamaForCausalLM`): SmolLM2 135M and 360M, TinyLlama 1.1B, Llama 3.2 1B, Falcon3 1B, Baguettotron, llama2.c stories15M | text-generation | yes, end to end: tested_models.md (all match ORT), `test/transmuter/text_test.exs` (SmolLM2 greedy text matches transformers), `test/transmuter_test.exs` | yes, `models/llama.rs` (also `quantized_llama.rs`, `llama2_c.rs`) | yes, `NormalLoaderType::Llama` | yes, `"LlamaForCausalLM"` |
| Llama 4 text (`Llama4ForCausalLM`): MobileLLM-R1 950M | text-generation | yes, tensors only: tested_models.md (q4 matches ORT) | no | no (only `Llama4ForConditionalGeneration`, see note 3) | no |
| SmolLM3 (`SmolLM3ForCausalLM`) | text-generation | yes, tensors only: tested_models.md (q4 matches ORT). `test/transmuter/text_test.exs` uses only its chat template | yes, `models/smol/smollm3.rs` (also `quantized_smollm3.rs`) | yes, `NormalLoaderType::SmolLm3` | yes, `"SmolLM3ForCausalLM"` |
| Apertus (`ApertusForCausalLM`): Apertus v1.1 0.5B, tiny random | text-generation | yes, end to end: tested_models.md (matches ORT, 16 greedy tokens of ORT), `test/transmuter/text_test.exs` | no | no | no |
| Qwen2 and Qwen2.5 (`Qwen2ForCausalLM`): Qwen2.5 0.5B, DeepSeek-R1-Distill-Qwen 1.5B | text-generation | yes, tensors only: tested_models.md (matches ORT) | yes, `models/qwen2.rs` (also `quantized_qwen2.rs`) | yes, `NormalLoaderType::Qwen2` | no |
| Qwen3 (`Qwen3ForCausalLM`, `Qwen3Model`): Qwen3 0.6B and 1.7B, Qwen3-Embedding 0.6B, Qwen3-Reranker 0.6B (`Qwen3ForCausalLM`, test only) | text-generation, feature-extraction, text-ranking | yes, end to end: tested_models.md (matches ORT, plus FP8 and YaRN exports end to end), `test/transmuter/text_test.exs` (Qwen3-Embedding against ORT, Qwen3-Reranker against sentence-transformers) | yes, `models/qwen3.rs` (also `quantized_qwen3.rs`) | yes, `NormalLoaderType::Qwen3`, `EmbeddingLoaderType::Qwen3Embedding` | yes, `"Qwen3ForCausalLM"`, `"Qwen3Model"` |
| Qwen3-MoE (`Qwen3MoeForCausalLM`): tiny random | text-generation | yes, tensors only: tested_models.md (matches ORT). `test/transmuter/generation_test.exs` runs it only in a KV cache test with no outside reference | yes, `models/qwen3_moe.rs` (also `quantized_qwen3_moe.rs`) | yes, `NormalLoaderType::Qwen3Moe` | no |
| Gemma (`GemmaForCausalLM`): tiny random | text-generation | yes, tensors only: tested_models.md (matches ORT) | yes, `models/gemma.rs` | yes, `NormalLoaderType::Gemma` | yes, `"GemmaForCausalLM"` |
| Gemma 3 text (`Gemma3ForCausalLM`, `Gemma3TextModel`): Gemma 3 270M and 1B, EmbeddingGemma 300M | text-generation, feature-extraction | yes, end to end: tested_models.md (matches ORT, EmbeddingGemma end to end), `test/transmuter/text_test.exs` (EmbeddingGemma against sentence-transformers) | yes, `models/gemma3.rs` (also `quantized_gemma3.rs`) | yes, `MultimodalLoaderType::Gemma3` (maps `"Gemma3ForCausalLM"`), `EmbeddingLoaderType::EmbeddingGemma` | yes, `"Gemma3ForCausalLM"`, `"Gemma3TextModel"` |
| Phi-3 (`Phi3ForCausalLM`): Phi-3.5-mini, Phi-4-mini, tiny random | text-generation | yes, tensors only: tested_models.md (Phi-4-mini and tiny random match ORT, Phi-3.5 q4f16 within noise) | yes, `models/phi3.rs` (has `partial_rotary_factor` for Phi-4-mini, also `quantized_phi3.rs`) | yes, `NormalLoaderType::Phi3` | yes, `"Phi3ForCausalLM"` |
| Granite 4.0-H, hybrid with Mamba-2 layers (`GraniteMoeHybridForCausalLM`): 350M and 1B | text-generation | yes, tensors only: tested_models.md (q4 matches ORT) | no: `models/granitemoehybrid.rs` stops with "mamba layers are not yet supported", see note 4 | yes, `NormalLoaderType::GraniteMoeHybrid` (`models/granite.rs` has the Mamba state) | no |
| LFM2 (`Lfm2ForCausalLM`): LFM2 350M, tiny random | text-generation | yes, end to end: tested_models.md (matches ORT), `test/transmuter/generation_test.exs` (greedy tokens of ORT on the tiny export) | yes, `models/lfm2.rs` (also `quantized_lfm2.rs`) | yes, `NormalLoaderType::Lfm2` | no |
| LFM2-MoE (`Lfm2MoeForCausalLM`): LFM2-8B-A1B | text-generation | yes, tensors only: tested_models.md (q4 matches ORT) | no (`lfm2.rs` has no expert layers) | yes, `NormalLoaderType::Lfm2Moe` | no |
| Falcon (`FalconForCausalLM`): falcon-rw-1b int8, tiny random | text-generation | yes, tensors only: tested_models.md (tiny random matches ORT. The int8 falcon-rw-1b matches on arm64 and differs on x86, see Known differences) | yes, `models/falcon.rs` | no | no |
| GPT-2 (`GPT2LMHeadModel`) | text-generation | yes, end to end: tested_models.md (matches ORT), `test/transmuter/text_test.exs` (greedy text matches transformers) | no (no GPT-2 file. `bigcode.rs` is GPTBigCode) | no | yes, `"GPT2LMHeadModel"` |
| GPT-J (`GPTJForCausalLM`): slovak-gpt-j-405M int8, tiny random | text-generation | yes, tensors only: tested_models.md (tiny random matches ORT. The int8 slovak-gpt-j-405M differs, see Known differences) | no | no | no |

### Text encoders

| Architecture | Task | Transmuter | candle 0.11.0 | mistral.rs 0.9.5 | Bumblebee 0.8.0 |
|---|---|---|---|---|---|
| BERT (`model_type` bert: `BertModel`, `BertForMaskedLM`, `BertForTokenClassification`, `BertForSequenceClassification`, also `HF_ColBERT` and `Contriever`): all-MiniLM-L6-v2, bge, bert-base, NER, ms-marco cross-encoder, paraphrase-multilingual-MiniLM, ColBERT, Contriever | feature-extraction, fill-mask, text-classification, token-classification | yes, end to end: tested_models.md (matches ORT), `test/transmuter/text_test.exs` (embeddings, NER, cross-encoder, ranking), `test/transmuter_test.exs` | yes, `models/bert.rs` | no | yes, `"BertModel"`, `"BertForMaskedLM"` and the other `Bert*` classes (not `HF_ColBERT` or `Contriever`) |
| DistilBERT (`DistilBertFor*`) | question-answering, zero-shot-classification, fill-mask, token-classification, text-classification | yes, end to end: tested_models.md (matches ORT), `test/transmuter/text_test.exs` (question answering, zero-shot classification) | yes, `models/distilbert.rs` | no | yes, `"DistilBertForQuestionAnswering"` and the other `DistilBert*` classes |
| RoBERTa (`RobertaForSequenceClassification`, `RobertaForQuestionAnswering`, `RobertaForMaskedLM`): roberta-base-go_emotions, roberta-base-squad2, distilroberta-base (test only) | text-classification, question-answering, fill-mask | yes, end to end: tested_models.md (matches ORT), `test/transmuter/text_test.exs` (distilroberta fill-mask gives the reference top token and score) | yes, `models/xlm_roberta.rs` (see note 5) | no | yes, `"RobertaForSequenceClassification"`, `"RobertaForQuestionAnswering"`, `"RobertaForMaskedLM"` |
| DeBERTa-v2 and v3 (`DebertaV2ForSequenceClassification`, `model_type` deberta-v2): nli-deberta-v3-xsmall, mdeberta-v3-base | zero-shot-classification, fill-mask | yes, tensors only: tested_models.md (matches ORT) | yes, `models/debertav2.rs` | no | no |
| ModernBERT (`ModernBertForSequenceClassification`, `ModernBertModel`): ModernBERT-base-nli, ruri-v3-30m, USER2-small | text-classification, sentence-similarity | yes, tensors only: tested_models.md (matches ORT) | yes, `models/modernbert.rs` | no | yes, `"ModernBertModel"`, `"ModernBertForSequenceClassification"` |
| MPNet (`MPNetForMaskedLM`): all-mpnet-base-v2 | feature-extraction | yes, tensors only: tested_models.md (matches ORT) | no | no | yes, `"MPNetForMaskedLM"` |
| Jina BERT v2 (`JinaBertForMaskedLM`): jina-embeddings-v2-small-en | feature-extraction | yes, tensors only: tested_models.md (matches ORT) | yes, `models/jina_bert.rs` | no | no |
| Nomic BERT (`NomicBertModel`): nomic-embed-text-v1.5 | feature-extraction | yes, tensors only: tested_models.md (matches ORT) | yes, `models/nomic_bert.rs` | no | yes, `"NomicBertModel"` |
| BigBird (`BigBirdForPreTraining`): bigbird-roberta-base | fill-mask | yes, end to end: tested_models.md (matches ORT, `fill_mask` top 5 tokens of ORT at 9 and 1809 tokens) | no | no | no |
| MarkupLM (`MarkupLMForPretraining`) | feature-extraction | yes, tensors only: tested_models.md (matches ORT) | no | no | no (LayoutLM is a different architecture) |
| MobileBERT (`MobileBertForSequenceClassification`) | zero-shot-classification | yes, tensors only: tested_models.md (matches ORT) | no | no | no |
| RoFormer (`RoFormerForMultipleChoice`): tiny random | multiple-choice | yes, tensors only: tested_models.md (matches ORT) | no | no | no |
| GLiNER (`model_type` gliner, no `architectures`): gliner_small-v2.1, gliner-pii-small (test only) | token-classification | yes, end to end: tested_models.md (matches ORT), `test/transmuter/text_gliner_test.exs` (entities of the gliner package) | no | no | no |

### Translation and summarization

| Architecture | Task | Transmuter | candle 0.11.0 | mistral.rs 0.9.5 | Bumblebee 0.8.0 |
|---|---|---|---|---|---|
| T5 (`T5ForConditionalGeneration`): two t5-small summarizers, t5-small (test only) | summarization, text-to-text | yes, end to end: tested_models.md (matches ORT), `test/transmuter/text_test.exs` (greedy text matches transformers) | yes, `models/t5.rs` (also `quantized_t5.rs`) | no (only a T5 text encoder for Flux in `diffusion_models/t5`) | yes, `"T5ForConditionalGeneration"` |
| Marian (`MarianMTModel`): opus-mt-en-ROMANCE, opus-mt-en-de (test only) | translation | yes, end to end: tested_models.md (matches ORT), `test/transmuter/text_test.exs` and `test/transmuter/generation_test.exs` (greedy and beam text match transformers) | yes, `models/marian.rs` | no | no |
| M2M100 and NLLB (`M2M100ForConditionalGeneration`) | translation | yes, end to end: tested_models.md (matches ORT), `test/transmuter/text_test.exs` (translation pipeline of transformers) | no | no | yes, `"M2M100ForConditionalGeneration"` |

### Speech and audio

| Architecture | Task | Transmuter | candle 0.11.0 | mistral.rs 0.9.5 | Bumblebee 0.8.0 |
|---|---|---|---|---|---|
| Whisper (`WhisperForConditionalGeneration`): whisper-tiny.en, whisper-base | automatic-speech-recognition | yes, end to end: tested_models.md (matches ORT), `test/transmuter/audio_test.exs` (transcripts and timestamps match transformers) | yes, `models/whisper/` (also `whisper/quantized_model.rs`) | no (Voxtral reads Whisper encoder settings, but there is no Whisper loader) | yes, `"WhisperForConditionalGeneration"` |
| Whisper audio classification (`WhisperForAudioClassification`): smart-turn v3 | voice-activity-detection (turn end) | yes, tensors only: tested_models.md (matches ORT) | no (`models/whisper/` has no classification head) | no | no |
| Moonshine (`MoonshineForConditionalGeneration`): Moonshine base | automatic-speech-recognition | yes, end to end: tested_models.md (the same tokens as ORT for 2 s, 6 s and 15 s) | no | no | no |
| wav2vec2 (`Wav2Vec2ForCTC`, `Wav2Vec2ForSequenceClassification`) | automatic-speech-recognition, audio-classification | yes, end to end: tested_models.md (CTC transcripts end to end, classifier matches ORT), `test/transmuter/audio_test.exs` (audio classification pipeline) | no | no | no |
| AST (`ASTForAudioClassification`) | audio-classification | yes, end to end: tested_models.md (matches ORT), `test/transmuter/audio_test.exs` (pipeline of transformers) | no | no | no |
| CLAP (`ClapModel`): clap-htsat-unfused (test only) | zero-shot-audio-classification | yes, end to end: `test/transmuter/audio_test.exs` (zero-shot audio classification matches the pipeline). Not in tested_models.md | no | no | no |
| Parakeet TDT 110M (NeMo transducer, sherpa-onnx export, by name) | automatic-speech-recognition | yes, end to end: tested_models.md (the same transcripts as ORT). No test | no | no | no |
| Silero VAD (by name) | voice-activity-detection | yes, tensors only: tested_models.md (matches ORT) | no (only `candle-examples/examples/silero-vad`, which runs the ONNX file on candle-onnx) | no | no |
| VITS (`VitsModel`): MMS-TTS English, Piper en_US lessac (Piper by name) | text-to-speech | yes, end to end: tested_models.md (MMS-TTS and Piper end to end), `test/transmuter/audio_test.exs` (VITS without noise matches transformers) | no | no | no |
| SpeechT5 (`SpeechT5ForTextToSpeech`) | text-to-speech | yes, end to end: tested_models.md, `test/transmuter/audio_test.exs` (SpeechT5 without noise matches transformers) | no | no | no |
| Kokoro / StyleTTS 2 (`model_type` style_text_to_speech_2): Kokoro 82M | text-to-speech | yes, end to end: tested_models.md (speech up to 505 phonemes. The tensors differ from ORT by phase rounding, see Known differences). `bench/kokoro_tts.exs`, no test | no | no (the only speech loader is `SpeechLoaderType::Dia`) | no |

### Vision

| Architecture | Task | Transmuter | candle 0.11.0 | mistral.rs 0.9.5 | Bumblebee 0.8.0 |
|---|---|---|---|---|---|
| ViT (`ViTForImageClassification`): vit-base-patch16-224 and two fine-tunes | image-classification | yes, end to end: tested_models.md (matches ORT), `test/transmuter/vision_test.exs` (image classification pipeline) | yes, `models/vit.rs` | no | yes, `"ViTForImageClassification"` |
| DINO v1 (`ViTModel`): dino-vits16 | image-feature-extraction | yes, tensors only: tested_models.md (matches ORT) | yes, `models/vit.rs` (public `Embeddings` and `Encoder`, the `Model` struct adds a classifier) | no | yes, `"ViTModel"` |
| DINOv2 (`Dinov2Model`): dinov2-small | image-feature-extraction | yes, end to end: tested_models.md (matches ORT), `test/transmuter/vision_test.exs` (image embedding) | yes, `models/dinov2.rs` (weight names of the Meta repository, not of the HF `Dinov2Model`) | no | yes, `"Dinov2Model"` |
| Swin (`SwinForImageClassification`) | image-classification | yes, tensors only: tested_models.md (matches ORT) | no | no | yes, `"SwinForImageClassification"` |
| Swin2SR (`Swin2SRForImageSuperResolution`): three checkpoints | image-to-image | yes, end to end: tested_models.md (matches ORT), `test/transmuter/vision_test.exs` (image to image pipeline) | no | no | no |
| ConvNeXt (`ConvNextForImageClassification`): convnext-tiny-224 (test only) | image-classification | yes, end to end: `test/transmuter/vision_test.exs` (image classification pipeline). Not in tested_models.md | yes, `models/convnext.rs` | no | yes, `"ConvNextForImageClassification"` |
| DETR (`DetrForObjectDetection`): detr-resnet-50 | object-detection | yes, end to end: tested_models.md (matches ORT), `test/transmuter/vision_test.exs` (post_process_object_detection of transformers) | no | no | no |
| YOLOS (`YolosForObjectDetection`): yolos-tiny | object-detection | yes, end to end: tested_models.md (matches ORT), `test/transmuter/vision_test.exs` | no | no | no |
| RF-DETR (`model_type` rf_detr): rfdetr_nano | object-detection | yes, end to end: tested_models.md (matches ORT), `test/transmuter/vision_test.exs` | no | no | no |
| SegFormer (`SegformerForSemanticSegmentation`): segformer-b0 | image-segmentation | yes, end to end: tested_models.md (matches ORT), `test/transmuter/vision_test.exs` (segmentation pipeline) | yes, `models/segformer.rs` | no | no |
| SAM (`SamModel`): sam-vit-base, SlimSAM 50 and 77 | mask-generation | yes, end to end: tested_models.md (matches ORT), `test/transmuter/vision_test.exs` (masks match transformers) | yes, `models/segment_anything/` | no | no |
| SAM 2.1 (`Sam2Model`): sam2.1-hiera-tiny | mask-generation | yes, end to end: tested_models.md (the same masks as ORT, IoU 1.0), `test/transmuter/vision_test.exs` | no (`models/hiera.rs` is the timm Hiera classifier, with no SAM 2 decoder) | no | no |
| SAM 3 tracker (`model_type` sam3_tracker) | mask-generation | yes, end to end: tested_models.md (matches ORT), `test/transmuter/vision_test.exs` | no | no | no |
| Depth Anything v1 and v2 (`DepthAnythingForDepthEstimation`) | depth-estimation | yes, end to end: tested_models.md (matches ORT), `test/transmuter/vision_test.exs` (depth estimation pipeline) | yes, `models/depth_anything_v2.rs` | no | no |
| ViTPose (`VitPoseForPoseEstimation`) | keypoint-detection | yes, tensors only: tested_models.md (matches ORT) | no | no | no |
| ISNet background removal (`model_type` isnet): ormbg | image-segmentation | yes, end to end: tested_models.md (matches ORT), `test/transmuter/vision_test.exs` (post-processing of transformers.js) | no | no | no |
| MODNet (`model_type` modnet) | image-segmentation | yes, tensors only: tested_models.md (matches ORT) | no | no | no |
| Real-ESRGAN x4 (by name) | image-to-image | yes, end to end: tested_models.md (upscaled image within 1.3e-5 of ORT). No test | no | no | no |
| LaMa (by name) | inpainting | yes, tensors only: tested_models.md (matches ORT) | no | no | no |
| FaceNet InceptionResnetV1 (by name) | face-recognition | yes, end to end: tested_models.md (embeddings within 1e-7 of ORT). No test | no | no | no |
| InsightFace buffalo_l: SCRFD and ArcFace (by name) | face-recognition | yes, end to end: tested_models.md (detection within 2.7e-5, embeddings with cosine 1.0). No test | no | no | no |
| VGG16 int8 (ONNX Model Zoo) | image-classification | yes, tensors only: tested_models.md (matches ORT) | yes, `models/vgg.rs` | no | no |
| AlexNet and ZFNet int8 (ONNX Model Zoo) | image-classification | yes, tensors only: tested_models.md (matches ORT) | no | no | no |
| GoogLeNet and Inception v1 (ONNX Model Zoo) | image-classification | yes, tensors only: tested_models.md (matches ORT) | no | no | no |
| DenseNet (ONNX Model Zoo densenet-12) | image-classification | yes, tensors only: tested_models.md (matches ORT) | no | no | no |
| Emotion FER+ (ONNX Model Zoo emotion-ferplus-8) | image-classification | yes, tensors only: tested_models.md (matches ORT) | no | no | no |
| Faster R-CNN (ONNX Model Zoo 10 and 12) | object-detection | yes, tensors only: tested_models.md (matches ORT) | no | no | no |
| Mask R-CNN (ONNX Model Zoo 12) | image-segmentation | yes, tensors only: tested_models.md (matches ORT) | no | no | no |

### Vision-language

| Architecture | Task | Transmuter | candle 0.11.0 | mistral.rs 0.9.5 | Bumblebee 0.8.0 |
|---|---|---|---|---|---|
| CLIP (`CLIPModel`): clip-vit-base-patch32 (test only) | zero-shot-image-classification, image embedding | yes, end to end: `test/transmuter/vision_test.exs` (zero-shot classification and image embedding). Not in tested_models.md | yes, `models/clip/` | no (`vision_models/clip.rs` is only a vision tower inside VLMs) | yes, `"CLIPModel"` |
| Chinese CLIP (`ChineseCLIPModel`) | zero-shot-image-classification | yes, tensors only: tested_models.md (matches ORT) | yes, `models/chinese_clip/` | no | no |
| MobileCLIP S0 and S2 (`model_type` clip, no `architectures`) | zero-shot-image-classification | yes, tensors only: tested_models.md (matches ORT) | yes, `models/mobileclip.rs` (configs for S1 and S2, none for S0) | no | no |
| SigLIP and SigLIP2 (`SiglipModel`. The tested SigLIP2 checkpoint has `model_type` siglip) | zero-shot-image-classification | yes, end to end: tested_models.md (6 of 6 match ORT), `test/transmuter/vision_test.exs` (sigmoid zero-shot classification) | yes, `models/siglip.rs` | no (`vision_models/siglip.rs` is only a vision tower inside VLMs) | no |
| OWL-ViT (`OwlViTForObjectDetection`) | zero-shot-object-detection | yes, end to end: tested_models.md (matches ORT), `test/transmuter/vision_test.exs` (pipeline) | no | no | no |
| OWLv2 (`Owlv2ForObjectDetection`) | zero-shot-object-detection | yes, end to end: tested_models.md (matches ORT), `test/transmuter/vision_test.exs` | no | no | no |
| Grounding DINO (`GroundingDinoForObjectDetection`) | zero-shot-object-detection | yes, end to end: tested_models.md (the same labels and detections as ORT. The tensors differ, see Known differences), `test/transmuter/vision_test.exs` | no | no | no |
| Florence-2 (`Florence2ForConditionalGeneration`): Florence-2 base, tiny random | image-text-to-text | yes, end to end: tested_models.md (tiny random matches ORT, base end to end), `test/transmuter/vision_test.exs` (generate and post_process_generation of transformers) | no | no | no |
| LLaVA (`LlavaForConditionalGeneration`): LLaVA-Interleave 0.5B (Qwen2 text, SigLIP vision), tiny random (Llama text, CLIP vision) | image-text-to-text | yes, end to end: tested_models.md (tiny random matches ORT, LLaVA-Interleave end to end), `test/transmuter/vision_test.exs` | yes, `models/llava/` (CLIP vision and Llama text only, see note 6) | yes, `MultimodalLoaderType::LLaVA` (Llama or Mistral text, CLIP vision, see note 6) | no |
| Qwen2-VL (`Qwen2VLForConditionalGeneration`): Qwen2-VL 2B | image-text-to-text | yes, end to end: tested_models.md (greedy text of ORT), `test/transmuter/vision_test.exs` | no | yes, `MultimodalLoaderType::Qwen2VL` | no |
| Qwen2.5-VL (`Qwen2_5_VLForConditionalGeneration`): Qwen2.5-VL 3B | image-text-to-text | yes, end to end: tested_models.md (greedy text of ORT), `test/transmuter/vision_test.exs` | no | yes, `MultimodalLoaderType::Qwen2_5VL` | no |
| Qwen3-VL (`Qwen3VLForConditionalGeneration`): Qwen3-VL 2B | image-text-to-text | yes, end to end: tested_models.md (matches ORT, greedy text of ORT), `test/transmuter/vision_test.exs` | yes, `models/qwen3_vl/` | yes, `MultimodalLoaderType::Qwen3VL` | no |
| SmolVLM (`Idefics3ForConditionalGeneration`): SmolVLM 256M | image-text-to-text | yes, end to end: tested_models.md (the same 100 tokens as ORT), `test/transmuter/vision_test.exs` (Idefics3 processor) | no | yes, `MultimodalLoaderType::Idefics3` | no |
| Gemma 3 vision (`Gemma3ForConditionalGeneration`): Gemma 3 4B, tiny random | image-text-to-text | yes, end to end: tested_models.md (matches ORT, greedy text of ORT), `test/transmuter/vision_test.exs` | no (`models/gemma3.rs` has text layers only) | yes, `MultimodalLoaderType::Gemma3` | no |
| Gemma 4 (`Gemma4ForConditionalGeneration`): Gemma 4 E2B | image-text-to-text | yes, tensors only: tested_models.md (audio encoder, embeddings and vision encoder match ORT. The decoder differs by f32 noise, see Known differences) | yes, `models/gemma4/` (text, vision and audio) | yes, `MultimodalLoaderType::Gemma4` | no |
| Mistral 3 with Pixtral vision (`Mistral3ForConditionalGeneration`): Ministral 3 3B | image-text-to-text | yes, end to end: tested_models.md (q4 files match ORT, greedy text of ORT), `test/transmuter/vision_test.exs` | no (`models/pixtral/` is the Pixtral LLaVA model, there is no Mistral3 class) | yes, `MultimodalLoaderType::Mistral3` | no |
| TrOCR (`VisionEncoderDecoderModel`, DeiT encoder and TrOCR decoder): trocr-small-handwritten | image-to-text | yes, end to end: tested_models.md (matches ORT), `test/transmuter/vision_test.exs` (text matches generate of transformers) | no: `models/trocr.rs` takes the ViT encoder of `vit.rs`, which cannot load the DeiT encoder of trocr-small, see note 7 | no | no |
| Vision encoder-decoder with ViT and BERT or GPT-2 (`VisionEncoderDecoderModel`): manga-ocr-base, vit-gpt2-image-captioning (test only) | image-to-text | yes, end to end: tested_models.md (manga-ocr matches ORT), `test/transmuter/vision_test.exs` (vit-gpt2 text matches generate of transformers) | no | no | no |
| PaddleOCR v4 detection and recognition (RapidOCR, by name) | image-to-text | yes, end to end: tested_models.md (the same text for three lines). No test | no (`models/paddleocr_vl/` is PaddleOCR-VL, a different architecture) | no | no |

### Image generation

| Architecture | Task | Transmuter | candle 0.11.0 | mistral.rs 0.9.5 | Bumblebee 0.8.0 |
|---|---|---|---|---|---|
| Stable Diffusion 1.5: UNet, VAE and CLIP text encoder (`UNet2DConditionModel`, `AutoencoderKL`, `CLIPTextModel`) | text-to-image | yes, tensors only: tested_models.md (text encoder, UNet and VAE decoder match ORT. The VAE encoder samples noise) | yes, `models/stable_diffusion/` (`StableDiffusionConfig::v1_5`) | no (the only diffusion loaders are `DiffusionLoaderType::Flux` and `FluxOffloaded`) | yes, `"UNet2DConditionModel"`, `"AutoencoderKL"`, `"CLIPTextModel"` |
| SD-Turbo (Stable Diffusion 2.1 UNet, by name) | text-to-image | yes, end to end: tested_models.md (UNet and text encoder near ORT, then 4-step images). No test | yes, `StableDiffusionConfig::v2_1` in `models/stable_diffusion/` (see note 8) | no | yes, `"UNet2DConditionModel"` (has `use_linear_projection`, see note 8) |
| ControlNet for SD 1.5 (scribble, by name) | text-to-image | yes, end to end: tested_models.md (residuals within 3.8e-5 of ORT, then a scribble-to-image run). No test | no | no | yes, `"ControlNetModel"` |

### Time series and video

| Architecture | Task | Transmuter | candle 0.11.0 | mistral.rs 0.9.5 | Bumblebee 0.8.0 |
|---|---|---|---|---|---|
| Chronos-Bolt (`model_type` chronos-bolt): tiny | time-series-forecasting | yes, end to end: tested_models.md (quantile forecasts within 1.2e-6 of ORT). No test | no | no | no |
| PatchTST (`PatchTSTForPrediction`) | time-series-forecasting | yes, tensors only: tested_models.md (matches ORT) | no | no | no |
| PatchTSMixer (`PatchTSMixerForPrediction`) | time-series-forecasting | yes, tensors only: tested_models.md (matches ORT) | no | no | no |
| TimeSformer (`TimesformerForVideoClassification`) | video-classification | yes, tensors only: tested_models.md (matches ORT) | no | no | no |

## Counts

A script counted the first word of each cell in the table above.

| Count | Value |
|---|---|
| Families in the table | 97 |
| Families with Transmuter "yes" | 97 (58 end to end, 39 tensors only) |
| Of these 97 families, candle 0.11.0 "yes" | 37 |
| Of these 97 families, mistral.rs 0.9.5 "yes" | 19 |
| Of these 97 families, Bumblebee 0.8.0 "yes" | 25 |
| Cells with "not checked" or "quantized only" | 0 |

Counts by section:

| Section | Families | candle | mistral.rs | Bumblebee |
|---|---|---|---|---|
| Language models | 16 | 10 | 11 | 7 |
| Text encoders | 13 | 7 | 0 | 6 |
| Translation and summarization | 3 | 2 | 0 | 2 |
| Speech and audio | 11 | 1 | 0 | 1 |
| Vision | 28 | 8 | 0 | 5 |
| Vision-language | 19 | 7 | 8 | 1 |
| Image generation | 3 | 2 | 0 | 3 |
| Time series and video | 4 | 0 | 0 | 0 |

Most families that mistral.rs loads are language models and VLMs. Its speech, diffusion and embedding loaders (Dia, FLUX, EmbeddingGemma, Qwen3-Embedding) cover few of the tested families. The table has 25 families that are language models or VLMs with a language-model decoder:

- the 16 language models
- 9 VLMs with a language-model decoder: LLaVA, Qwen2-VL, Qwen2.5-VL, Qwen3-VL, SmolVLM, Gemma 3 vision, Gemma 4, Mistral 3 and Florence-2

Of these 25 families, mistral.rs has 19, candle has 13 and Bumblebee has 7.

The table counts only families that Transmuter tested. So it does not show the families where the other engines are ahead. The lists below give the notable families that each engine has and that Transmuter does not test.

## Families that the other engines have and Transmuter does not test

- candle 0.11.0: Mamba and Mamba-2 (`mamba.rs`, `mamba2.rs`), Mistral, Mixtral, DeepSeek-V2, Gemma 2, RecurrentGemma, RWKV v5, v6 and v7, Phi-1 and Phi-2 (`phi.rs`, `mixformer.rs`), StarCoder2, GPT-BigCode, StableLM, OLMo and OLMo 2, GLM-4, ChatGLM, Yi, MPT, Granite (dense), Moondream, PaliGemma, BLIP, ColPali, Voxtral, Parler-TTS, MetaVoice, CSM, the audio codecs EnCodec, Mimi, DAC and SNAC, Stable Diffusion XL and XL-Turbo, Stable Diffusion 3 (`mmdit/`), Flux, Würstchen, Z-Image, ResNet, EfficientNet, MobileNetV4, BEiT, EVA-02, FastViT, RepVGG, NV-Embed v2, Stella, PaddleOCR-VL.
- mistral.rs 0.9.5: Mistral, Mixtral, Gemma 2, Phi-2, Phi-3.5-MoE, StarCoder2, DeepSeek-V2, DeepSeek-V3, GLM-4 with its MoE variants, GPT-OSS, HunYuan v1 dense and MoE, Qwen3-Next, Qwen3.5 and Qwen3.5-MoE, Phi-3 vision, Phi-4 multimodal, Idefics2, LLaVA-NeXT, Llama 3.2 Vision (`VLlama`), Llama 4, Gemma 3n, MiniCPM-o, Qwen3-VL-MoE, LFM2-VL, Voxtral, Dia (text to speech), FLUX. mistral.rs also has PagedAttention, ISQ quantization and GGUF loading. This table does not measure these features.
- Bumblebee 0.8.0: ALBERT, BART, mBART, Blenderbot, BLIP, LayoutLM, DeiT, ResNet, GPT-NeoX, GPT-BigCode, Mistral, Phi-1 and Phi-2, the ModernBERT decoder, XLM-RoBERTa and CamemBERT (with the RoBERTa module), the Stable Diffusion safety checker.

Notable families from these lists that Transmuter does not test:

- Mistral (text only), Mixtral, Gemma 2, DeepSeek-V2 and V3, GPT-OSS, pure Mamba, RWKV, Llama 3.2 Vision, Llama 4 multimodal, BART, Stable Diffusion XL, Stable Diffusion 3, Flux

The tiny Qwen3-MoE case of Transmuter covers the routing of Mixtral, but it is a Qwen3-MoE checkpoint.

## Notes

1. Each Rust "yes" comes from source code only. I ran no engine. A "yes" can still fail on a tested checkpoint because of a detail of its config. Notes 4 to 8 give the cases that I found.
2. candle main: the files under `candle-transformers/src/models/` at main (`27c7147`, 2026-12-03) are the same as at 0.11.0. The GitHub tree API also lists the directories, but the file paths are equal. No family is only on candle main.
3. MobileLLM-R1 is `Llama4ForCausalLM`. mistral.rs maps only `Llama4ForConditionalGeneration` (`MultimodalLoaderType::Llama4`). A search for `Llama4ForCausalLM` and `llama4_text` in `mistralrs-core/src` found nothing. candle has no Llama 4 file.
4. candle Granite 4.0-H: `granitemoehybrid.rs` reads the `layer_types` of the config. For each Mamba layer, its `load` function stops with "mamba layers are not yet supported in GraniteMoeHybrid inference". Both tested configs have Mamba layers. granite-4.0-h-1b has 40 layers and granite-4.0-h-350m has 32 layers, each with `attention` and `mamba` entries. So candle cannot run these checkpoints. mistral.rs `models/granite.rs` has a Mamba layer cache with an SSM state.
5. candle RoBERTa: candle has no file named for RoBERTa. `xlm_roberta.rs` loads the weight prefix `roberta.` and the head `classifier.dense` and `classifier.out_proj`. These are the weight names of RoBERTa checkpoints. The file has masked LM and sequence classification heads. It has no question-answering head for roberta-base-squad2.
6. LLaVA: candle `llava/` uses `ClipVisionTransformer` and `Llama`. mistral.rs `llava15.rs` and `llava_next.rs` accept a `text_config.model_type` of `llama` or `mistral`, with a CLIP vision tower. The tiny random LLaVA (CLIP vision, Llama text) fits both engines. LLaVA-Interleave 0.5B (SigLIP vision, Qwen2 text) fits neither.
7. candle TrOCR: `trocr.rs` takes `Embeddings` and `Encoder` from `vit.rs`. The `vit.rs` embeddings have a CLS token and `num_patches + 1` position embeddings. The tested trocr-small-handwritten has a DeiT encoder (`model_type` deit), which adds a distillation token, so it has `num_patches + 2` position embeddings. Thus candle cannot load this checkpoint, and the cell is "no". The candle TrOCR example uses trocr-base and trocr-large, which have a ViT encoder.
8. SD-Turbo: the `unet/config.json` of `stabilityai/sd-turbo` has `_class_name` `UNet2DConditionModel`, `cross_attention_dim` 1024, `use_linear_projection` true and `attention_head_dim` [5, 10, 20, 20]. candle `StableDiffusionConfig::v2_1` has the same values. The candle flag `--sd-version turbo` is SDXL-Turbo, a different model. The Bumblebee UNet spec reads `attention_head_dim` as a number or a list, and it reads `use_linear_projection`. I did not run either engine on SD-Turbo.
9. candle also has candle-onnx, a generic ONNX runner (`candle-examples/examples/onnx`, `silero-vad`). The rules of this table count only `candle-transformers` model code, so candle-onnx is out of scope. Its operator coverage is a separate comparison.
10. The Bumblebee map has `"BertModel"` but not `HF_ColBERT` or `Contriever`. The ColBERT and Contriever checkpoints have BERT weights, so they are in the BERT row with a note in the cell.
11. Transmuter also has 255 cases with one graph for each operator variant, and q4, int8 and fp16 variants of many repositories. The table does not count them as families.
