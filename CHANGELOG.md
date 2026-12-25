# Changelog

## [3.1.0](https://github.com/georgeguimaraes/transmuter/compare/v3.0.0...v3.1.0) (2026-12-25)


### Features

* Add the image_buckets option to run the images of Qwen3-VL in buckets of patches ([fd53a68](https://github.com/georgeguimaraes/transmuter/commit/fd53a68e24227fe7c32fb6c10251d93367c2a65d))
* Give the cuDNN workspace of the attention block as its second output ([2ce8f95](https://github.com/georgeguimaraes/transmuter/commit/2ce8f953439e0ad768fdac8f2a373309b4cfcf88))
* Keep the recurrent state of hybrid decoders in generation ([ac01a47](https://github.com/georgeguimaraes/transmuter/commit/ac01a4717ffbba248a098c5da9b1cde40a5824c7))
* Reuse a shared prefix in causal reranking ([0b4cc63](https://github.com/georgeguimaraes/transmuter/commit/0b4cc635ded6ca6bc22bcc3132ed1bc4110a86b3))
* Run each serving and ContinuousBatching process on its own EMLX command queue ([c2ebafb](https://github.com/georgeguimaraes/transmuter/commit/c2ebafbbc4c30c0667f884e9202d991f43b3eddf))


### Bug Fixes

* Account for cached prefix copies before admitting requests ([1bcd5cb](https://github.com/georgeguimaraes/transmuter/commit/1bcd5cb76d26f8cb72e402ca718aa4b1ef95764a))
* Compile without the optional dependencies again ([188a565](https://github.com/georgeguimaraes/transmuter/commit/188a5655645d9f61d21e6915891c34b267391fc5))
* Decode the stream of a task with the decode of its result ([76d66bb](https://github.com/georgeguimaraes/transmuter/commit/76d66bb0e4c3c013269172e0997cd226a4bbb38f))
* Dequantize each weight in one call and check the device memory of a load ([71458fd](https://github.com/georgeguimaraes/transmuter/commit/71458fde441ae676f8aa5bc768420451fde3d56a))
* Free the slots and the example that compile_steps uses for the image features ([46d98ea](https://github.com/georgeguimaraes/transmuter/commit/46d98eadb5a9016f5eb127dd8ddbd2904e946a7c))
* Grow the buffers of a server to its largest capacity at once above a growth limit ([8d9bd95](https://github.com/georgeguimaraes/transmuter/commit/8d9bd95ea48904e4492d83347544044cd8835d9f))
* Keep padding out of image feature selection ([9647ed5](https://github.com/georgeguimaraes/transmuter/commit/9647ed51f70d86151a6363d641fdd50b79808ebd))
* Keep the out-of-memory error of compile_steps on EXLA 1.2 ([55a7de3](https://github.com/georgeguimaraes/transmuter/commit/55a7de33bf6b2dda22fa3b262aa6ee3e1b9450dc))
* Move serving outputs to the host at one boundary and compile on the caller queue ([880536c](https://github.com/georgeguimaraes/transmuter/commit/880536cf0889b64c8415973661febeb8da4b3113))
* Read the rows of a table with GatherElements as a Gather at load ([16ca4fd](https://github.com/georgeguimaraes/transmuter/commit/16ca4fd8188beb6918723d6aec3f73b353b826b7))
* Release the zero cache of the compile of the generation steps ([e4b0673](https://github.com/georgeguimaraes/transmuter/commit/e4b0673d31e79893b5fe309ce45a308d9a579c68))
* Unroll the decode loops in the trace on EMLX so that packed weights stay quantized ([de1627f](https://github.com/georgeguimaraes/transmuter/commit/de1627f334196ebbf1832a21eaa962de7d1940e1))
* Wait for complete byte fallback runs before streaming text ([26e0e3e](https://github.com/georgeguimaraes/transmuter/commit/26e0e3e87815ba1ce89e4dcd9443d4772f6279ba))


### Miscellaneous

* **deps:** Bump amannn/action-semantic-pull-request ([#11](https://github.com/georgeguimaraes/transmuter/issues/11)) ([922eab5](https://github.com/georgeguimaraes/transmuter/commit/922eab5024cba9717bcb6118c25fda506dea5ab8))
* **deps:** Bump googleapis/release-please-action from 5.0.0 to 5.0.2 ([#14](https://github.com/georgeguimaraes/transmuter/issues/14)) ([f802e64](https://github.com/georgeguimaraes/transmuter/commit/f802e64ffd7564bf23b75c0fe7a4654aba5104de))
* **deps:** Bump mint to 1.12.1 and hpax to 1.1.1 ([#16](https://github.com/georgeguimaraes/transmuter/issues/16)) ([619e785](https://github.com/georgeguimaraes/transmuter/commit/619e7858d1f367395dd99080933f4fa9506ea8d3))
* **deps:** Update dependencies ([bf54c15](https://github.com/georgeguimaraes/transmuter/commit/bf54c1590fccdb10a1fdd71872bbbc046ad2f02f))


### Documentation

* Add a guide with benchmarks against vLLM, mistral.rs, candle and Bumblebee ([a06ac9a](https://github.com/georgeguimaraes/transmuter/commit/a06ac9ada7bd8c2cf6d4f22adf3d22cfabe6e32f))
* Compare Transmuter and vLLM across workloads ([641589f](https://github.com/georgeguimaraes/transmuter/commit/641589f98fda8548f78ddcafa9ffba039eed515c))
* Explain CUDA memory allocation for continuous batching ([da3aed8](https://github.com/georgeguimaraes/transmuter/commit/da3aed806e85e5726fa454f2442089f761b9b8a2))
* Give each topic one home in the guides ([5f90532](https://github.com/georgeguimaraes/transmuter/commit/5f905328a8866647267119272b0c9bc20affd58b))
* Give the host memory of compiled functions on CUDA and two settings that decrease it ([0a750ae](https://github.com/georgeguimaraes/transmuter/commit/0a750ae802f1b0dbcfb6de57307150ccc9151baa))
* Install Transmuter 3.0 from Hex in the notebooks ([f6d51ed](https://github.com/georgeguimaraes/transmuter/commit/f6d51ed4a18e14da95f594e824edbc58da29a8bc))
* Keep two facts of the old audio sections of the pipelines guide ([80bd493](https://github.com/georgeguimaraes/transmuter/commit/80bd493f7895f2b39dc13528d5adec00ceed6610))
* List all processors of image_text_to_text in the vision guide ([998910e](https://github.com/georgeguimaraes/transmuter/commit/998910ed9f1f999bca88db5fa1539bc59196fe56))
* Make the README a short overview ([3a08c63](https://github.com/georgeguimaraes/transmuter/commit/3a08c632a09ef8f2bbb61ef0ba276880013000b9))
* Move the coverage and the tested models to a new guide ([0a8c5e6](https://github.com/georgeguimaraes/transmuter/commit/0a8c5e6c44256a6af2eb8fced2c875ed3e8882f8))
* Move the Kokoro note to the start of the text-to-speech section ([c64894c](https://github.com/georgeguimaraes/transmuter/commit/c64894c0ccfae48f050d71385f67ddbc11d9e03d))
* Print the tables of tested models for the new guide ([df125b4](https://github.com/georgeguimaraes/transmuter/commit/df125b4147ebad39caac9b9de418130a5354ec7a))
* Remove use_cache_branch from the static cache example of compile/3 ([aedddbc](https://github.com/georgeguimaraes/transmuter/commit/aedddbc2a8d01f39006296f01b377bcbe20c977e))
* Show how to reuse compiled EXLA programs after a restart ([e298de7](https://github.com/georgeguimaraes/transmuter/commit/e298de7b622da9c32c1be34542053bdffd9e2325))
* Show how to size serving batches under load ([6971122](https://github.com/georgeguimaraes/transmuter/commit/6971122f337bc7d77f0596b85a15b7cccb41832b))
* Show the error text of UnknownValueError as the exception gives it ([37e5d39](https://github.com/georgeguimaraes/transmuter/commit/37e5d39a526bddbe0da3e49812b92f6ac44385e5))
* Split four long sentences of the refactor ([ce2a480](https://github.com/georgeguimaraes/transmuter/commit/ce2a480451cf8e54f3fa71aa14762377ce9f5fb5))
* Tell that the tests download many models ([12918f3](https://github.com/georgeguimaraes/transmuter/commit/12918f34f72cdfd555cca47c92af1bb1d2abce55))
* Tell that XLA changes some f32 divisions to a multiplication ([f1469a5](https://github.com/georgeguimaraes/transmuter/commit/f1469a5559aba8e7f5457e3e83dff3a264bfa902))
* Tell which servings run Florence-2 and LLaVA in the vision guide ([8a113b8](https://github.com/georgeguimaraes/transmuter/commit/8a113b8b5c0c3a924632dbfc3e45d9244161cb47))
* Use sentence case in the guide titles and order the guides for a new user ([befe875](https://github.com/georgeguimaraes/transmuter/commit/befe87542a2971b65d50cb4b6156dea56e455cb2))
* Use the sentence-case guide titles in two moduledocs and keep the long-audio Whisper results ([ecb0b27](https://github.com/georgeguimaraes/transmuter/commit/ecb0b2719a266306d75c13454f512f234c5a6bc3))


### Tests

* Check that the decode steps write the KV cache in place on EMLX ([1c471e9](https://github.com/georgeguimaraes/transmuter/commit/1c471e9aeae27f82b355c99d31c4fb0804dcb891))
* Count the dead device buffers on a host client of the test only ([bed7927](https://github.com/georgeguimaraes/transmuter/commit/bed792748c026a41faaf6048151a8fcf332001e0))
* Make the random inputs of the GroupQueryAttention mask test on the backend under test ([31b44ff](https://github.com/georgeguimaraes/transmuter/commit/31b44ff9206358da2f0a7a75476ad7c29ad180cd))
* Take only the events of the server of the test in the ContinuousBatching tests ([#15](https://github.com/georgeguimaraes/transmuter/issues/15)) ([1ba76dc](https://github.com/georgeguimaraes/transmuter/commit/1ba76dcbe597d9242cf0d65580c4529ee4300352))


### Continuous Integration

* Publish with clang and allow a publish of an existing tag ([be0e959](https://github.com/georgeguimaraes/transmuter/commit/be0e959c1829cb6c8bd2c6d815d60afac7fb0e7f))


### Performance Improvements

* Add 64 and 256 tokens to the default text lengths ([cba7a60](https://github.com/georgeguimaraes/transmuter/commit/cba7a60162b1ea26e6c40e9f0643662e19632b6d))
* Batch two prompt chunks in one ragged step ([deeb7e3](https://github.com/georgeguimaraes/transmuter/commit/deeb7e3a0abcbd51aad9ce7745a1eef51435cfa0))
* Compile embedding pooling with the encoder on EMLX ([c874929](https://github.com/georgeguimaraes/transmuter/commit/c874929f9e86ec336192ecbce0d0da2d1bb38191))
* Fuse attention with scaled queries and inverted masks ([86eb576](https://github.com/georgeguimaraes/transmuter/commit/86eb57672aae69569bb6d2434aceb32a3069cfe2))
* Give the keys after the key lengths -inf in the MLX attention kernel ([c65fe89](https://github.com/georgeguimaraes/transmuter/commit/c65fe89150b8c4d305cb62626bcade4bd6e3e94f))
* Group fixed-output text batches by sequence length ([d11965d](https://github.com/georgeguimaraes/transmuter/commit/d11965d541520dd2940c277a228ad4823173a8d2))
* Keep grouped KV heads and fuse RMSNorm through redundant casts ([97e63a6](https://github.com/georgeguimaraes/transmuter/commit/97e63a649f42d7140e25cdfa52a73ee207f998e2))
* Let cuDNN read live keys directly from the KV cache ([19eeae4](https://github.com/georgeguimaraes/transmuter/commit/19eeae4334b3d1bdbafa08a048876baaec46ff33))
* Make the zero binaries with the bit syntax ([eb00309](https://github.com/georgeguimaraes/transmuter/commit/eb00309eb7c2afdda668b69d7afc38164a7f8478))
* Merge compatible packed Q8 projections on EMLX ([35be142](https://github.com/georgeguimaraes/transmuter/commit/35be1427a67df39153177279710e90440a21376e))
* Merge packed Q4 projections on the EMLX GPU ([1282026](https://github.com/georgeguimaraes/transmuter/commit/12820260d989923e6d87b0896b4c33ae2e9df9fb))
* Project only the scoring tokens for causal rerankers ([78154aa](https://github.com/georgeguimaraes/transmuter/commit/78154aadf2f462d268167e26201cb005c7c148c1))
* Read fewer KV positions for short contexts ([6026659](https://github.com/georgeguimaraes/transmuter/commit/6026659f0128c7f762866b424c1b2c0d56226aca))
* Reduce prefill width when the fixed cache leaves little memory ([d50d4b6](https://github.com/georgeguimaraes/transmuter/commit/d50d4b6a1c7ce582eba91900e4abf4edaa8dada3))
* Reuse a common prefix across reranking batches ([7a06a0b](https://github.com/georgeguimaraes/transmuter/commit/7a06a0b5c36bf081daa938e6c1e52f27c9f4c596))
* Reuse sorted top-k scores for top-p sampling ([588cc4e](https://github.com/georgeguimaraes/transmuter/commit/588cc4ef217909c75461cfd5216210c3111891bd))
* Run full decode loops for non-streaming generation ([1a39cf0](https://github.com/georgeguimaraes/transmuter/commit/1a39cf016e71596f5ddc84d4f4e32abebd07b781))
* Run the prompt of an idle group in as few steps as possible ([365f342](https://github.com/georgeguimaraes/transmuter/commit/365f342880cdede4115747efc5483df330d25150))
* Use 128-token chunks for prompts that join active streams ([f608152](https://github.com/georgeguimaraes/transmuter/commit/f60815215e44dc991dd174aefaab38986453c6aa))
* Write the scalar inputs of a step with the bit syntax ([#17](https://github.com/georgeguimaraes/transmuter/issues/17)) ([08c69ed](https://github.com/georgeguimaraes/transmuter/commit/08c69ed77826ff1ca3da16de8d27ceb6cd421795))

## [3.0.0](https://github.com/georgeguimaraes/transmuter/compare/v2.0.0...v3.0.0) (2026-12-01)


### ⚠ BREAKING CHANGES

* Transmuter needs Nx 1.1, and EMLX 0.6 or EXLA 1.1. EXLA 1.1 does not compile with GCC, so build it with clang (CC=clang CXX=clang++) until an xla release has the fix of elixir-nx/xla#136.
* Run the servings without stream: true in :execute mode

### Features

* Add a continuous batching server for :in_place decoders ([450aa53](https://github.com/georgeguimaraes/transmuter/commit/450aa53d971ca9eb03a4b30513dad37b137ef8a5))
* Add a ShareGPT serving bench for ContinuousBatching and OpenAI servers ([a2b794b](https://github.com/georgeguimaraes/transmuter/commit/a2b794b93478e93470d1c42d68b894e9217145e2))
* Add Transmuter.to_host/1 for inputs that go to another node ([a189a51](https://github.com/georgeguimaraes/transmuter/commit/a189a51e515a5e07543ad90a10e8f728e3f5b52d))
* Decode the prompts of different lengths of a merged decoder together ([6999a2d](https://github.com/georgeguimaraes/transmuter/commit/6999a2d747cfe1b25735ed8e5bf2319066e993cb))
* Emit batch and request events from the servings of the tasks ([a093615](https://github.com/georgeguimaraes/transmuter/commit/a093615e0b1fea902c1ba2bf395df0e0e6aa5e8a))
* Emit request, refusal and KV cache events from ContinuousBatching ([dac804d](https://github.com/georgeguimaraes/transmuter/commit/dac804dab3dd886d175188b76fceed7c922cc847))
* Give each request of ContinuousBatching its own :max_new_tokens ([18d0b04](https://github.com/georgeguimaraes/transmuter/commit/18d0b0490d9ff5f75ca9593428058b8f229e61af))
* Give merged decoders a cross function for the cross-attention cache ([f5e7648](https://github.com/georgeguimaraes/transmuter/commit/f5e7648e69de50c405260e8380ff97b9eb3d2800))
* Give the position offset a value for each token in ragged steps ([5e2f4aa](https://github.com/georgeguimaraes/transmuter/commit/5e2f4aae7ed3531888327c6a5812b90b3f6506c7))
* Let the input of a ContinuousBatching request give more than one row ([b9e1990](https://github.com/georgeguimaraes/transmuter/commit/b9e1990126581544d1671181ed38dd9877ee8068))
* Let the requests of merged decoders join a running group ([417f017](https://github.com/georgeguimaraes/transmuter/commit/417f01760b614306e617fd3e7aea203377e1b443))
* Log why a decoder runs its prompts without ragged steps ([784ebfd](https://github.com/georgeguimaraes/transmuter/commit/784ebfd39f04f3329fca8ecf2d4800cb4b7c0950))
* Reuse a stored prompt prefix in :append ([9b398dd](https://github.com/georgeguimaraes/transmuter/commit/9b398dd5de157c50641b75bb75ea302302922f5f))
* Reuse the keys and values of a stored prompt prefix in ContinuousBatching ([c9d025a](https://github.com/georgeguimaraes/transmuter/commit/c9d025a91b8c7131f52d6c1482895fd1b673a5e0))
* Run a graph and its tail many times in one compiled while loop ([e51a065](https://github.com/georgeguimaraes/transmuter/commit/e51a065524b5c971fc94eb7921d59c2e21b2f16d))
* Run ContinuousBatching requests from other nodes of a cluster ([0c7e6a5](https://github.com/georgeguimaraes/transmuter/commit/0c7e6a54e009259986d41d8741fc71812217973d))
* Run decode loops on EMLX ([8cec223](https://github.com/georgeguimaraes/transmuter/commit/8cec223027719510daa10fdec8212b51ee216385))
* Run Marian and Florence-2 requests in the continuous generation server ([1dd5ad3](https://github.com/georgeguimaraes/transmuter/commit/1dd5ad3d52d76a622e7be0677a56b8f684d9d54e))
* Run ragged steps for decoders whose attention bias reads the mask ([8258e4b](https://github.com/georgeguimaraes/transmuter/commit/8258e4befc37097e3a2e7be1b0eb77e04d94cd56))
* Run the attention core as an Nx block on every backend ([8c98026](https://github.com/georgeguimaraes/transmuter/commit/8c980268d9768e7bf27385cda66a84817259f2a2))
* Run the continuous batching server for decoders in :append ([2ba52c2](https://github.com/georgeguimaraes/transmuter/commit/2ba52c2d2da91bcec33c5a579abf975630a9bfc5))
* Run the continuous batching server for vision language models ([bb80ca2](https://github.com/georgeguimaraes/transmuter/commit/bb80ca25b364543f1151a34751609925bf14ccaf))
* Run the servings without stream: true in :execute mode ([cff0c26](https://github.com/georgeguimaraes/transmuter/commit/cff0c26d65749fc38197ea2480380b7ee050ccbc))
* Run Whisper speech-to-text in ContinuousBatching ([1843831](https://github.com/georgeguimaraes/transmuter/commit/184383184b8811140c3a0f2ff7f0f1645a919bcd))
* Send a ContinuousBatching request to the server of the name with the most room ([1d942c7](https://github.com/georgeguimaraes/transmuter/commit/1d942c7cc8c5a74db148f621f351835275d470b0))
* Stream ContinuousBatching text across nodes and try the next server of a full queue ([ec0a188](https://github.com/georgeguimaraes/transmuter/commit/ec0a188e84d1c3c1cffd7a45852eee9a9126330d))
* Use the attention kernels of MLX 0.32.4 ([0b483fd](https://github.com/georgeguimaraes/transmuter/commit/0b483fd5b35874220f8f8c3493cb289882b0a747))


### Bug Fixes

* Collect the garbage of generation after 256 MB of released buffers ([f26b816](https://github.com/georgeguimaraes/transmuter/commit/f26b81667756862cef2887cb17f9ad3994dd642b))
* Compile the vision encoder for a real image when the task starts ([76bbb21](https://github.com/georgeguimaraes/transmuter/commit/76bbb210f09632b509e58bb8e2f981ef76166169))
* Count the buffers of both capacities in the peak of a growth ([467f4f8](https://github.com/georgeguimaraes/transmuter/commit/467f4f852a9bbc6825b2c69cadc87e224ff6e90e))
* Count the chunks of a ragged step from the prefix and fit them to the capacity ([5ba17fa](https://github.com/georgeguimaraes/transmuter/commit/5ba17fa72258227c2068a3e889eb3ccb5c8544f4))
* Count the outputs of a subgraph as reads from the graph around it ([c93f5be](https://github.com/georgeguimaraes/transmuter/commit/c93f5beaab5964c9f9e521840de7ae12a9fdfae6))
* End the scopes of a function that raises in Transmuter.Shared.collect/1 ([75861b9](https://github.com/georgeguimaraes/transmuter/commit/75861b918e6c3f55b511d936e824edc9254906a5))
* End the scopes of Transmuter.Shared that a call of Nx.Serving.run/2 makes ([04528f3](https://github.com/georgeguimaraes/transmuter/commit/04528f30c564b640ed7dbcaabc3ccbe590205c95))
* Erase the info of a killed ContinuousBatching server from persistent_term ([fd339c5](https://github.com/georgeguimaraes/transmuter/commit/fd339c5b5055cfb3ee1d3b043f11bdf44473988a))
* Estimate the temporaries of a ContinuousBatching step from what the step builds ([578fc9c](https://github.com/georgeguimaraes/transmuter/commit/578fc9cb966185dc2cb162916941adebf38af74f))
* Evaluate the group state that compiled calls write on EMLX ([dbf1358](https://github.com/georgeguimaraes/transmuter/commit/dbf135870db78adb818c87c34468fda672574191))
* Evaluate the params that the device computes at the load ([4001def](https://github.com/georgeguimaraes/transmuter/commit/4001defbbfab400b9d0b3dda6f8b77dd728ccea1))
* Free the state of a generation when its group ends ([21f2d2c](https://github.com/georgeguimaraes/transmuter/commit/21f2d2cfb8fbb9382a597fd8c3572c0a0a693673))
* Fuse the attention core when its Where comes before a constant scale ([8cf1bc3](https://github.com/georgeguimaraes/transmuter/commit/8cf1bc3f93b91abe6bdea69ff4e0a0825f314b2b))
* Gather on the first axis again for the gradient on EMLX ([23f3db0](https://github.com/georgeguimaraes/transmuter/commit/23f3db08886b15d528cbcd6e8c6cd3d4696220d6))
* Give image features only to the image tokens of a prompt ([7dc4a44](https://github.com/georgeguimaraes/transmuter/commit/7dc4a44fc3634632f04d5fb0a8d1950d3b96a0fc))
* Give no dims to the inputs without a shape and lift only values without the batch ([bf97c53](https://github.com/georgeguimaraes/transmuter/commit/bf97c538b7fe93ae2054f410afe61b3395fc28a2))
* Give one-token steps on the branch with cache to a decoder whose steps of several tokens fail on a past ([704b478](https://github.com/georgeguimaraes/transmuter/commit/704b47802a7c623aa22b9751b1dc01f6a0cc7e51))
* Give the offset of a lifted read one axis more than its value ([462197f](https://github.com/georgeguimaraes/transmuter/commit/462197f9844f3362be3a117d1c358f573af921e1))
* Give the params and the dequantized q4 weights the compute type at load ([b7430fb](https://github.com/georgeguimaraes/transmuter/commit/b7430fbd19da07d566e5bd4eeba65402510d3b4f))
* Keep a cache of exact length for each decoder without an offset for each row ([f557c79](https://github.com/georgeguimaraes/transmuter/commit/f557c79f8f3fbdfa738361ad637ac872d493503e))
* Keep fine below 0.2 for the applications that use EMLX or EXLA ([c2c9d34](https://github.com/georgeguimaraes/transmuter/commit/c2c9d3416dc11038cdb764a192bd126d7840a43f))
* Keep the mask of the MLX attention kernel finite on the GPU ([782812d](https://github.com/georgeguimaraes/transmuter/commit/782812d30d0e8d91cd6b5f753ae8bc7900cf00f2))
* Limit the buffer of a merged decoder to the rows of its position table ([b77dd67](https://github.com/georgeguimaraes/transmuter/commit/b77dd671a56f2b4c6b22afeb80525f2e6aa3b7a1))
* Raise ArgumentError for an input that is not an image in Featurizer.process/3 ([09c82d8](https://github.com/georgeguimaraes/transmuter/commit/09c82d8b03495a64f7ab4a0123be465a3b76b764))
* Raise in Expand on dimensions that do not broadcast ([b3160d3](https://github.com/georgeguimaraes/transmuter/commit/b3160d328acc17ee3b92443e69c0f620b4db6fdc))
* Read only small static values as lists in MergedDecoder ([cfd9ef2](https://github.com/georgeguimaraes/transmuter/commit/cfd9ef2219612dbc92662542dd6d278861d9a333))
* Read the external data of a renamed export from the data file of its model file ([27f4c36](https://github.com/georgeguimaraes/transmuter/commit/27f4c36f2504218fc8a0ea3e280a9e69d5829531))
* Read the length of the past from the attention mask in :grow ([0d48ef7](https://github.com/georgeguimaraes/transmuter/commit/0d48ef7cf139ecaa3376a39950c12e6f5af44d50))
* Refuse a ContinuousBatching request that never fits before it waits ([2009ede](https://github.com/georgeguimaraes/transmuter/commit/2009ede086442f6699cac8abd9ba1af41da3f2c1))
* Run the prompt of a merged decoder as one step without cache ([f595133](https://github.com/georgeguimaraes/transmuter/commit/f5951331c7f6562eff38d5deb3ce0635062825a9))
* Run the tail of a compiled graph when a break node ends the graph ([d37d905](https://github.com/georgeguimaraes/transmuter/commit/d37d905ce74fa44ba08cfd78123d406571292ff4))
* Scatter 64-bit integers in 32-bit parts again ([c0e82b7](https://github.com/georgeguimaraes/transmuter/commit/c0e82b7e4f3553909c7a063fffaa0c8bebc293f2))
* Squeeze with a reshape again ([45ebf5e](https://github.com/georgeguimaraes/transmuter/commit/45ebf5ea94c37865c90989f2f5a08146d2d72638))
* Squeeze with a reshape, so that a chain of Squeeze nodes compiles ([b11e2d3](https://github.com/georgeguimaraes/transmuter/commit/b11e2d3ac6dee9eed6f8889f16a2026fc55895bc))
* Start the valid rows of a row in :in_place at its first row ([5c3908f](https://github.com/georgeguimaraes/transmuter/commit/5c3908fa46fa4c11f442f4080efe71888496f67a))
* Take the capacity of a ContinuousBatching server from the device memory ([a2740c8](https://github.com/georgeguimaraes/transmuter/commit/a2740c872cda98c338aa7d3aadf084d166bda531))


### Miscellaneous

* **ci:** Publish to Hex with a workload identity instead of an API key ([0b266e3](https://github.com/georgeguimaraes/transmuter/commit/0b266e380da07b44b559e8986bf51dc6f4e29fc0))
* Delete the model downloads of the reference scripts at exit ([e18e9ee](https://github.com/georgeguimaraes/transmuter/commit/e18e9ee081d8b521420aa2020a0f7f8188322867))
* **deps:** Bump all dependencies ([764d03d](https://github.com/georgeguimaraes/transmuter/commit/764d03dc49eed9a7bbdcede2298ba9290dcbba84))
* **deps:** Bump amannn/action-semantic-pull-request ([#9](https://github.com/georgeguimaraes/transmuter/issues/9)) ([f1f4a59](https://github.com/georgeguimaraes/transmuter/commit/f1f4a595f93b78dc2ceca5dc4db99e64d2f03ce0))
* Require Nx 1.1, EXLA 1.1 and EMLX 0.6 ([770a248](https://github.com/georgeguimaraes/transmuter/commit/770a2480a5e304b25ddb6c827f71d5fabb2b9151))
* Update stb_image to 1.0.1 ([7c5a203](https://github.com/georgeguimaraes/transmuter/commit/7c5a20338d0ec4bd9b95bee5dad01539c2d636e0))
* Use Enum.map_join in the continuous generation test ([a36f466](https://github.com/georgeguimaraes/transmuter/commit/a36f466636522d3e67fa426ed44dc84d8105cdbc))


### Documentation

* Add a guide for distributed nodes ([6bc27ea](https://github.com/georgeguimaraes/transmuter/commit/6bc27ea152edb96cb4f23360fb718f620cfca078))
* Add a guide for telemetry in production ([aeb4a57](https://github.com/georgeguimaraes/transmuter/commit/aeb4a57fc4e6b8bbe080f5d9ba458d426864cb30))
* Add Livebook notebooks for a chat server, search and speech to text ([0016560](https://github.com/georgeguimaraes/transmuter/commit/0016560031907223d2838a327acf6e88e2c33635))
* Compare the server with the serving, and give the cost of the encoder on EMLX ([a61d97f](https://github.com/georgeguimaraes/transmuter/commit/a61d97fdf72ff82d9d3e61ab3b6b143ccf53f829))
* Describe the list limits and Whisper timestamps in the distributed guide ([4744458](https://github.com/georgeguimaraes/transmuter/commit/4744458663e2fc43d759187ed22294fcd2ac3573))
* Drop the note on EMLX :cpu programs on the GPU ([f9d5482](https://github.com/georgeguimaraes/transmuter/commit/f9d548203741b11218a90de764a3f4397a62167a))
* Fix the notebooks after a run in Livebook ([70e6cd9](https://github.com/georgeguimaraes/transmuter/commit/70e6cd9224da5cf7051a0865385ac2ec10d47826))
* Give the cost of a remote call and the pick of the server with the most room in the distributed guide ([2311dbc](https://github.com/georgeguimaraes/transmuter/commit/2311dbcd0ef6c842309c3f5e510b56f0c9b6cbda))
* Group the tested models of the README by area ([c806e82](https://github.com/georgeguimaraes/transmuter/commit/c806e82d6e1f8650d61e3e70846005b21ed4b228))
* Install Transmuter 3.0 with Nx 1.1 and EMLX 0.6 or EXLA 1.1 ([5f1091d](https://github.com/georgeguimaraes/transmuter/commit/5f1091d39f786a5327ea33759a0721631c7b6e92))
* Measure the batch throughput again, and give the rule of the groups by length ([10c6686](https://github.com/georgeguimaraes/transmuter/commit/10c6686df93c334a0826c127b5b2e189978d55ca))
* Say that EXLA reports the allocator limit on CUDA ([516eab4](https://github.com/georgeguimaraes/transmuter/commit/516eab4829ad1c2ddd53c9db6ca49ded1073f15e))
* Say that f32 params above 65504 become infinity with compute_type :f16 ([2e67777](https://github.com/georgeguimaraes/transmuter/commit/2e67777547fa96b9ceaab8a075c17e31d955ed1c))
* Say which decoders run a group for each prompt length ([aca9c7f](https://github.com/georgeguimaraes/transmuter/commit/aca9c7fe5c9ec23b95481e12d2fb1525f00f9306))
* Set the correctly rounded f32 division of XLA on CUDA ([02d8f4f](https://github.com/georgeguimaraes/transmuter/commit/02d8f4f65a9a53048f4f8104834ad0ebdc7a72d1))
* Tell EMLX users to set the MLX cache limit ([db2fe0f](https://github.com/georgeguimaraes/transmuter/commit/db2fe0f654ac62235ed92f8f83a957c7f27c42f1))
* Tell users to upgrade all nodes of a cluster together ([b99b7ee](https://github.com/georgeguimaraes/transmuter/commit/b99b7eeccb593471f9868672024f703841cae489))
* Use version 2.0 of Transmuter in the installation examples ([9b9729b](https://github.com/georgeguimaraes/transmuter/commit/9b9729b1c47d508c26c7ffa22468743ebea7200b))


### Code Refactoring

* Compile the steps in parallel on EMLX too ([9e0be65](https://github.com/georgeguimaraes/transmuter/commit/9e0be65c0955a70138fabae571e7932446ec408b))
* Do not evaluate the group state after each call ([3b59e94](https://github.com/georgeguimaraes/transmuter/commit/3b59e947384948128a1c91b1183a2864e50cf757))
* Drop the literal tags of the EMLX compile cache key ([f0324cf](https://github.com/georgeguimaraes/transmuter/commit/f0324cf843e8164d4213e459b9c61f656499c278))
* Find the reads with the batch on axis 0 from the forward walk of the positions ([694d606](https://github.com/georgeguimaraes/transmuter/commit/694d606e68ee453936846f68394b557f44929210))
* Free released buffers without a garbage collection ([a273e46](https://github.com/georgeguimaraes/transmuter/commit/a273e46c93135f786791ac28cdf4a0731cbcd61e))
* Gather on the axis of the node ([778405a](https://github.com/georgeguimaraes/transmuter/commit/778405a69d0f6f8b69ba7b4f358ff4c54f101e20))
* Give each row of generation its own step and budget ([cc3da36](https://github.com/georgeguimaraes/transmuter/commit/cc3da36e1134eda5f431572dea9eb39f7431037d))
* Give removed tokens -inf, as in transformers ([4e7aea8](https://github.com/georgeguimaraes/transmuter/commit/4e7aea82107735605e8f89ebcfd662723ba7df0d))
* Keep a cache of exact length for a decoder without an offset for each row ([06aeecd](https://github.com/georgeguimaraes/transmuter/commit/06aeecdc2796b80bc5b8e753a2485ba8157d82d3))
* Keep zero-size values as Nx tensors on the host ([b4e4126](https://github.com/georgeguimaraes/transmuter/commit/b4e41265c1332211d748cb79015d45f5758f90d5))
* Let requests join a running group of generation ([6aaa285](https://github.com/georgeguimaraes/transmuter/commit/6aaa28572e641d9d3d45d00b252c9766cc4ffb37))
* Read only the key lengths in the mask of the attention core ([669b95e](https://github.com/georgeguimaraes/transmuter/commit/669b95e3c3faf10b0510b8402348c3f353a2d417))
* Remove the steps of new prompts alone ([95afb21](https://github.com/georgeguimaraes/transmuter/commit/95afb210c2b27e4ca1a66e213f8361c956f62361))
* Rename Transmuter.ContinuousGeneration to Transmuter.ContinuousBatching ([ed79ce8](https://github.com/georgeguimaraes/transmuter/commit/ed79ce874d0d6a1bc3c1e96fddf3a6aa44663f96))
* Run beam search in the steps of a group, one search for each slot ([6310361](https://github.com/georgeguimaraes/transmuter/commit/63103612f03971878597a6d5db2014d16bead718))
* Scatter 64-bit integers with Nx.indexed_add and Nx.indexed_put ([c96e2ba](https://github.com/georgeguimaraes/transmuter/commit/c96e2ba7cbdde880eedaf339e9e14aed824c8b54))
* Squeeze with Nx.squeeze ([cf9cf30](https://github.com/georgeguimaraes/transmuter/commit/cf9cf30d27b348ed03e69b496d41461629fa6bbf))
* Trace a static scalar as a constant ([6af5d0e](https://github.com/georgeguimaraes/transmuter/commit/6af5d0e95e6310d184712bafc4ddf5389e894961))
* Use Nx.logical_not in the timestamp processor of Whisper ([fc7c159](https://github.com/georgeguimaraes/transmuter/commit/fc7c15981d7450dc39d864b4c0103cdeb9f0cd3a))


### Tests

* Build the fold_in data of the random test as s64 ([c3aae23](https://github.com/georgeguimaraes/transmuter/commit/c3aae230b90d1b32cd796fed3295f413ba746b4e))
* Call the servings of each/2, generation and zero-shot entity recognition from another node ([e43cb2a](https://github.com/georgeguimaraes/transmuter/commit/e43cb2a51497969f31fab509e1096312505f97a3))
* Compare the decode loops with one step by tokens and log-probabilities within 1e-4 ([579a646](https://github.com/georgeguimaraes/transmuter/commit/579a64654aa56306aed8c0ce06e3c95b05dd3c67))
* Compare token_logprobs to ONNX Runtime within 2e-4 ([0abdd0f](https://github.com/georgeguimaraes/transmuter/commit/0abdd0fbbc48da707ac43e9cc7a918af22eccdc5))
* Expect the ArgumentError of a serving in a caller on another node ([0be6496](https://github.com/georgeguimaraes/transmuter/commit/0be649677ee27d4da2d3462fbe92d6ba78fae273))
* Give the CUDA test client no preallocated arena ([badc623](https://github.com/georgeguimaraes/transmuter/commit/badc62349e6c44876ed7a24d777c795aaad10404))
* in both cache modes, with greedy selection and with sampling from a seed, a request that joins a running group at a later step, and a request in the row of a request that ended, give the tokens that they give alone. The test fails when the key of a row folds the number of new tokens of the oldest row, the step of the group before cc3da36. ([6aaa285](https://github.com/georgeguimaraes/transmuter/commit/6aaa28572e641d9d3d45d00b252c9766cc4ffb37))
* largest/2 gives the values and indices of Nx.top_k on the test backend, with ties in one chunk and across chunks, a last chunk with fewer values than k, rows of min_finite and of -inf, and k above the square-root chunk. The test fails when the padding has the largest value of the tensor. ([4532eb3](https://github.com/georgeguimaraes/transmuter/commit/4532eb346ae2961a239239a5c11dfcd84e603c8c))
* Pin the Ministral 3 revision of the Pixtral and image-text-to-text references ([09ecc6e](https://github.com/georgeguimaraes/transmuter/commit/09ecc6e8473dd44528a81fadd6c4f5a28f839a46))
* prompts of 229, 31 and 4 tokens, where the longest row ends early and the buffers grow from 256 to 512 rows, give the tokens of each row alone. The test fails when the valid rows include the gap rows, when the write offset is the longest length, and when the growth uses the longest length. ([9e4e6d0](https://github.com/georgeguimaraes/transmuter/commit/9e4e6d0142701ec184b0ce45c450f0b92bba5432))
* Record a stuck EMLX call before the test times out ([b84604e](https://github.com/georgeguimaraes/transmuter/commit/b84604edac951c6a4515b322ba5416bb5550fb18))
* Skip the tests that need more device memory than the test device has ([44fc4c3](https://github.com/georgeguimaraes/transmuter/commit/44fc4c381df6a874871f3e71403cbb32968b3da7))
* Skip the tests whose needs the test machine does not have ([231028d](https://github.com/georgeguimaraes/transmuter/commit/231028d9ff6f53bd58fa15d9f24d632258369805))
* Split the test of the decoder without an If into one test for each form ([d6af549](https://github.com/georgeguimaraes/transmuter/commit/d6af549ab7dacf2456297632c77861da0335aa0c))


### Continuous Integration

* Build EXLA with clang ([795485c](https://github.com/georgeguimaraes/transmuter/commit/795485c98c299d404040b9dd5af40c9e6b07a0bf))
* Compile Transmuter without its optional dependencies ([91c53bf](https://github.com/georgeguimaraes/transmuter/commit/91c53bfe00d4802c06817e87d77ac86bca59d261))
* Give the EMLX tests 180 s on the macOS runner ([886f6fe](https://github.com/georgeguimaraes/transmuter/commit/886f6fe193435bb3ac9962e54096973c6fb42f24))


### Performance Improvements

* Build the host inputs of each step from runs of values ([23db9ee](https://github.com/georgeguimaraes/transmuter/commit/23db9eeb7e743ee0aadb74c4a8cef36f82496bf5))
* Compact the :append buffers when a step does not fit ([d4a5770](https://github.com/georgeguimaraes/transmuter/commit/d4a57702252cace7512eff312609a562003b0437))
* Compile the step shapes of compile_steps in parallel from templates ([c65b4d0](https://github.com/georgeguimaraes/transmuter/commit/c65b4d09cbeeef7ab294e6b51583217f49e3285b))
* Compile the steps of new prompts alone in parallel in compile_steps ([2c28daa](https://github.com/georgeguimaraes/transmuter/commit/2c28daa66932b36ca96011ad366e58acd6b11bb7))
* Compute the logits of one position in each generation step ([257d241](https://github.com/georgeguimaraes/transmuter/commit/257d24187855988ba7972167413a1fd9a403bf64))
* Compute the logits of one position in the branches of merged decoders ([39a7ad1](https://github.com/georgeguimaraes/transmuter/commit/39a7ad15915f8c289c3bd0be2a8110d4382db437))
* Count only the device buffers that a release frees toward a collection ([ae189e4](https://github.com/georgeguimaraes/transmuter/commit/ae189e4523b59878eedff9168d257aa38cf02ae9))
* Cut the tiles and the global tile of Idefics3 in its compiled function ([5cf735d](https://github.com/georgeguimaraes/transmuter/commit/5cf735da030eae01e6bff1699772abb486285bf2))
* Donate the buffers of the KV cache to each generation step ([d666a25](https://github.com/georgeguimaraes/transmuter/commit/d666a257724bb2dc859d0fe2136ca14feb9d065a))
* Evaluate the state outputs of a step with its selection on EMLX ([19ba3df](https://github.com/georgeguimaraes/transmuter/commit/19ba3dfdc24bed8aa7302baebe86e0e7cf275e0d))
* Fuse the attention cores of the Florence-2, moonshine, T5 and llama2.c exports ([b838031](https://github.com/georgeguimaraes/transmuter/commit/b83803138bfd4d8c34083ab5b545ca87e7936ede))
* Give Apertus a position offset for each row ([e82553e](https://github.com/georgeguimaraes/transmuter/commit/e82553e748c9a035fd448dc6d7605e8cbfc7ba61))
* Give Apertus its rotary positions from the position offset in :in_place ([efe448a](https://github.com/georgeguimaraes/transmuter/commit/efe448af3ab134cbf833fa646dcec2f05588fca2))
* Give merged decoders whose positions meet the tokens an offset for each row ([8bce974](https://github.com/georgeguimaraes/transmuter/commit/8bce974969497f1dfac90830d08976d32e7f1ba5))
* Give moonshine a position offset for each row ([43b081e](https://github.com/georgeguimaraes/transmuter/commit/43b081e77d53627069d0bcdc0baa656bd9cd567d))
* Give T5 a position offset for each row ([f83be7a](https://github.com/georgeguimaraes/transmuter/commit/f83be7ae2cffc4591467dfc0b33c4377b82b02e7))
* Give the branch without cache the powers of two up to 64, then 512 ([b025c00](https://github.com/georgeguimaraes/transmuter/commit/b025c002a0dcec963b7863678ae74654adf284e1))
* Give the causal mask of GroupQueryAttention to the attention core as a bias ([3e0015e](https://github.com/georgeguimaraes/transmuter/commit/3e0015e77faa644395f9a3198d49e31d4ec1a9a3))
* Give the GroupQueryAttention bias only the keys that the lengths do not hide ([cba522b](https://github.com/georgeguimaraes/transmuter/commit/cba522be3f4f018195cf4ae9eb8d302e82d39f06))
* Give the params to a compiled segment as one tuple ([0d94907](https://github.com/georgeguimaraes/transmuter/commit/0d949077bb13d63bab312ff5a3f626ae63203bc8))
* Give the running rows a token in each step of a join ([d09a89b](https://github.com/georgeguimaraes/transmuter/commit/d09a89bcd956ca8f62fcd7c477b1ed4321931a7d))
* Give the steps three widths and compile them before the server starts ([2a8134f](https://github.com/georgeguimaraes/transmuter/commit/2a8134f62a9ebe762543d9082ba9b6309011c3cc))
* Grow the KV buffers of generation in power-of-two capacities ([5397a24](https://github.com/georgeguimaraes/transmuter/commit/5397a240cc9af1295a6a19317f07adf4a147c595))
* Grow the KV cache buffers by a quarter of their power of two ([af827ef](https://github.com/georgeguimaraes/transmuter/commit/af827efaa33a2cd5f4cafe801dd384a1f96dbb93))
* Keep an f16 KV cache in f16 in the attention core ([3b9c65c](https://github.com/georgeguimaraes/transmuter/commit/3b9c65c7873ab97b8526772c48d5fa8ee01cc74e))
* Keep the token state of the logits processors on the device ([92029aa](https://github.com/georgeguimaraes/transmuter/commit/92029aac27a050931737d77a9ad395a6412bd0ad))
* Merge the matmuls that read one input when a model moves to a backend ([cd758bc](https://github.com/georgeguimaraes/transmuter/commit/cd758bc96e75777f9a6f82407496e54b9905b182))
* Move the cache one buffer at a time and free each old buffer after its copy ([356042c](https://github.com/georgeguimaraes/transmuter/commit/356042cb72055b843de52f14462e8616b622d4de))
* Move the merged M2M100 and NLLB decoders to :append ([3baec5c](https://github.com/georgeguimaraes/transmuter/commit/3baec5cc03771dfba8b20e8af2314fb0f7eed859))
* Move the merged moonshine decoder to :append ([72a9717](https://github.com/georgeguimaraes/transmuter/commit/72a9717bac451fd91a95b45528679c0edc26b0fe))
* Move the merged T5 decoder to :append ([70f1ae2](https://github.com/georgeguimaraes/transmuter/commit/70f1ae22d1c81166cae52193514747b40131eb34))
* Read only the live keys in cuDNN attention with key lengths ([3c3e6de](https://github.com/georgeguimaraes/transmuter/commit/3c3e6dee4fd9f1426abd996a6d7e40bae1ff7e87))
* Read the selection without the integer outputs of the step ([c41ef40](https://github.com/georgeguimaraes/transmuter/commit/c41ef400b39423288a323c9931894094710e41ff))
* Remove the costs of each request from the joins of merged decoders ([69fc0cf](https://github.com/georgeguimaraes/transmuter/commit/69fc0cf38ff8751d8c9975794868983815711e08))
* Run merged decoders without position_ids with a KV buffer ([8533f12](https://github.com/georgeguimaraes/transmuter/commit/8533f12e1596b6dc176887d98fbd238d28ee6574))
* Run short prompt parts in steps of width 16 and 32 ([990fae1](https://github.com/georgeguimaraes/transmuter/commit/990fae1e6c13f0f0b85327675730e9e782f9cd78))
* Run the decode loops of decoders with :embed and of the Whisper timestamps ([dbf6668](https://github.com/georgeguimaraes/transmuter/commit/dbf66689d203bac001404b32c9e8d0c602dd0fc4))
* Run the decoders of Gemma 3 and Qwen-VL with GroupQueryAttention in :in_place ([242b2a2](https://github.com/georgeguimaraes/transmuter/commit/242b2a2e1556c94aa9bfa77f57497e18a08508bb))
* Run the featurizer steps of an image in one compiled function for each bucket ([568499e](https://github.com/georgeguimaraes/transmuter/commit/568499e4056f0f5e565376731390fb86da49d7b1))
* Run the first step of a new group of a merged decoder on the branch without cache ([c0a84f0](https://github.com/georgeguimaraes/transmuter/commit/c0a84f0a253590e837f8d8a22c2b6a25145fff2e))
* Run the image steps of the VLM processors in one compiled function for each bucket ([ee0e3a3](https://github.com/georgeguimaraes/transmuter/commit/ee0e3a30916c5c665f12ca42a9c8de3016a49fdf))
* Run the preprocess of the next requests while the worker encodes ([beee0f4](https://github.com/georgeguimaraes/transmuter/commit/beee0f4bdda602f4e04ce542eea00c965993256e))
* Run the prompts of new rows alone by default in :in_place ([148edb1](https://github.com/georgeguimaraes/transmuter/commit/148edb11be72ff6dc2e8fbb6f3e85c9ff3a706a4))
* Run the prompts of new rows in a step of their own rows with :alone_prompts ([f4642ff](https://github.com/georgeguimaraes/transmuter/commit/f4642ffafbb26d2ac34882eb1d3ba3da01e1fec3))
* Run the prompts of new rows in ragged steps with the decode tokens ([750bcaa](https://github.com/georgeguimaraes/transmuter/commit/750bcaadd8e7682bee0660c360e16e23da8ed583))
* Run the token selection in the compiled program of each step ([a1eea43](https://github.com/georgeguimaraes/transmuter/commit/a1eea43cb9be9a662391c103e3094d2fb30d590d))
* Run the vision encoder on each tile from the tensors on the host ([c5c5b24](https://github.com/georgeguimaraes/transmuter/commit/c5c5b24c69c9fa8ae534d1455449b2a4e6a7bb6b))
* Run up to :decode_steps decode steps in one call ([deaa55e](https://github.com/georgeguimaraes/transmuter/commit/deaa55eaa0b391311b662f2f3cd6cdcf43ff1af0))
* Shrink the buffers of a group only when the measured costs show that the move pays ([8125a92](https://github.com/georgeguimaraes/transmuter/commit/8125a92585ec2431659811c83159dcf5e91c27f0))
* Shrink the buffers of a group to the capacity of the rows that run ([ed04ebd](https://github.com/georgeguimaraes/transmuter/commit/ed04ebd7d4ac4b1a1d834eddca7ebfc2abdffae7))
* Start the output of the chunked attention loop from a value of q ([f75053a](https://github.com/georgeguimaraes/transmuter/commit/f75053a3c4f06e0274f7aec6abf8e7570570a9ea))
* Take the top_k of generation in two stages ([4532eb3](https://github.com/georgeguimaraes/transmuter/commit/4532eb346ae2961a239239a5c11dfcd84e603c8c))
* Write only the new rows of the GroupQueryAttention cache ([fff8aa9](https://github.com/georgeguimaraes/transmuter/commit/fff8aa9c5dc3308a22f5e30c7d943b76ec558b77))
* Write the new cache rows of :append in the program of the step ([0e8b2f3](https://github.com/georgeguimaraes/transmuter/commit/0e8b2f3d4b28fc3b4017513f9bca2fccc8456d35))
* Write the new rows of :append for all batch rows at one offset ([9e4e6d0](https://github.com/georgeguimaraes/transmuter/commit/9e4e6d0142701ec184b0ce45c450f0b92bba5432))

## [2.0.0](https://github.com/georgeguimaraes/transmuter/compare/v1.0.1...v2.0.0) (2026-10-25)


### ⚠ BREAKING CHANGES

* Transmuter.EMLX.params/2 is removed. Call Transmuter.EMLX.move/2, which returns the model with its params on EMLX and the packed MatMulNBits nodes changed to match, and use that model: `model = Transmuter.EMLX.move(model, device: :gpu)`.
* Transmuter.Generation.generate/5 returns each token as a list, [id] or [id, logprob] with token_logprobs: true. Transmuter.Audio.WordTimestamps.words/3 returns {text, elements} for each word. The :init function of Transmuter.Serving.generation/4 returns lists of integers, f32 values and lists of them, and :postprocess gets them as a flat list of integers, with each f32 value as its bits.

### Features

* Add a prepare step to the servings of Transmuter.Serving ([cf9ea1e](https://github.com/georgeguimaraes/transmuter/commit/cf9ea1ef4ace3622f567343c528ff6458e1d5637))
* Add audio classification to Transmuter.Audio ([3735e6a](https://github.com/georgeguimaraes/transmuter/commit/3735e6a5f1f76d897c725da3b07167a22eb36094))
* Add background removal to Transmuter.Vision ([d12b5b6](https://github.com/georgeguimaraes/transmuter/commit/d12b5b6f3a88f084c4aee91e69470168b5d7d231))
* Add beam search to Transmuter.Generation ([bc98483](https://github.com/georgeguimaraes/transmuter/commit/bc98483df06e42b4cbf882d0802d28f9f8eb3706))
* Add depth estimation to Transmuter.Vision ([4efc993](https://github.com/georgeguimaraes/transmuter/commit/4efc9931245d5ca8c5c0933bbb4fbaebbdeb47e6))
* Add EXLA as optional backend dependency ([03bf9a6](https://github.com/georgeguimaraes/transmuter/commit/03bf9a684914ad36aaa0bb40e9a339d19b2a5079))
* Add Florence-2 to Transmuter.Vision.image_to_text ([a978950](https://github.com/georgeguimaraes/transmuter/commit/a9789508ae65133891ac06770fbdbff3a8bbee8e))
* Add image segmentation to Transmuter.Vision ([5bd24a8](https://github.com/georgeguimaraes/transmuter/commit/5bd24a89ceac1e66353eab120ecd98f16c454df6))
* Add image to image to Transmuter.Vision ([0dd2f9c](https://github.com/georgeguimaraes/transmuter/commit/0dd2f9c80d09d3f79221533b4f48667f9d881525))
* Add mask generation to Transmuter.Vision ([81949e9](https://github.com/georgeguimaraes/transmuter/commit/81949e9c18dbcdf575c994bcd7dbdfeb21a41441))
* Add mix transmuter.graph to write the graph view of a model ([a0aec6e](https://github.com/georgeguimaraes/transmuter/commit/a0aec6e5720d2d811d18dfa3551f6be435830cee))
* Add NLLB and M2M100 translation to text_to_text ([738b2a2](https://github.com/georgeguimaraes/transmuter/commit/738b2a206fe7267e13a099b181f5f80c77b49813))
* Add offline mode to Transmuter.Hub ([3c7a29e](https://github.com/georgeguimaraes/transmuter/commit/3c7a29e938f646b30a50c3f6e7f3565f78a83db6))
* Add the :revision option to Transmuter.Hub ([5b37438](https://github.com/georgeguimaraes/transmuter/commit/5b3743816df415d0815ba07001898a6082a8f956))
* Add the Gemma 3 image processor for image-text-to-text ([0bb2314](https://github.com/georgeguimaraes/transmuter/commit/0bb23140b7737379298c0fde9b2f8678d1af5adf))
* Add the logits processors that read the tokens of a row ([94bb905](https://github.com/georgeguimaraes/transmuter/commit/94bb9050d6804545dbd713c05417cc38c79063e6))
* Add the Pixtral processor of Mistral 3 models ([b077c08](https://github.com/georgeguimaraes/transmuter/commit/b077c08462d3eacd7d6e2472a10d7ec218e90d0d))
* Add Transmuter.Graph to show the graph with what Transmuter does ([3e11cba](https://github.com/georgeguimaraes/transmuter/commit/3e11cbaad14aa7445763d55e9811827c7a146846))
* Add Transmuter.Text.text_ranking/2 to rank documents for a query ([04a107d](https://github.com/georgeguimaraes/transmuter/commit/04a107d225acb8054d5145f4d6ca7634e49b8c8d))
* Add word timestamps to Transmuter.Audio.speech_to_text ([fe27084](https://github.com/georgeguimaraes/transmuter/commit/fe27084aa7453063e8db2a7ac3f0383a762cc36f))
* Add zero-shot audio classification to Transmuter.Audio ([8819473](https://github.com/georgeguimaraes/transmuter/commit/8819473f7ca731aab872e19f55d1a504b9c034f0))
* Add zero-shot entity recognition with GLiNER ([603a5dc](https://github.com/georgeguimaraes/transmuter/commit/603a5dc8f4baeec375d1fa8920b9ac31b5956118))
* Add zero-shot object detection to Transmuter.Vision ([7d85d86](https://github.com/georgeguimaraes/transmuter/commit/7d85d867dd45ac77cb80bc68294a57e9646b7811))
* Answer chats about images with image_text_to_text ([4211aba](https://github.com/georgeguimaraes/transmuter/commit/4211abaa2190f1dad6a2aa14a502a1ce53d1a7d1))
* Answer chats about images with Qwen2-VL ([a27cca6](https://github.com/georgeguimaraes/transmuter/commit/a27cca6068c640bbb1af315a7c5978fe09ee92b5))
* Caption images with image_to_text ([45b4492](https://github.com/georgeguimaraes/transmuter/commit/45b4492993f84a6d69edaa2969fd869f5c980b0d))
* Clean up tokenization spaces in Tokenizer.decode ([db63c5d](https://github.com/georgeguimaraes/transmuter/commit/db63c5da33b2b71a96ae3591511b6afe1b2d7e99))
* Detect objects with object_detection ([b8be3ee](https://github.com/georgeguimaraes/transmuter/commit/b8be3eef42de7569c9408ee07bb8879227aa899f))
* Download a Hub file again when its ETag changes ([3120e24](https://github.com/georgeguimaraes/transmuter/commit/3120e24e71fb785196bf95034dadff925471fe91))
* Emit telemetry events for the Hub cache and the EXLA disk cache ([1cb3c0a](https://github.com/georgeguimaraes/transmuter/commit/1cb3c0a73ccda7fbdfab48a000c42a834a0054bf))
* Generate from token embeddings with image features ([83b992c](https://github.com/georgeguimaraes/transmuter/commit/83b992c373917132bd2d03733186b6a680a59ce9))
* Give fixed values from random operators with noise: false ([b753222](https://github.com/georgeguimaraes/transmuter/commit/b753222c9261c580fb4e9d48a6e50aee1de66d56))
* Give Generation the positions of each prompt ([ac5c6aa](https://github.com/georgeguimaraes/transmuter/commit/ac5c6aa9570b928e2db12fcba610989aa627e548))
* Give the log-probability of each generated token ([c5e3550](https://github.com/georgeguimaraes/transmuter/commit/c5e355038318ff60cc456bda435b5750ac99a741))
* Give the ONNX attributes of each node in the graph view ([b42da56](https://github.com/georgeguimaraes/transmuter/commit/b42da5609e4ad8c614b8357675b6bf062c8dc89c))
* Give the reason of a graph break in the segment compile event ([2735fff](https://github.com/georgeguimaraes/transmuter/commit/2735fff1fa1d2224dcfef9cb9af94a2938d91316))
* Give Transmuter.Featurizer the SAM image processors ([6e46550](https://github.com/georgeguimaraes/transmuter/commit/6e4655098befdf7ebd6f684823460e6699a7496b))
* Give UnknownValueError the id of the traced expression ([1fe99a5](https://github.com/georgeguimaraes/transmuter/commit/1fe99a5950e07259f04227c7cf8635a546ad4ec8))
* Keep only the graph outputs that the outputs option names ([7a6303e](https://github.com/georgeguimaraes/transmuter/commit/7a6303ee5c0caae3bce5c5a41a6a2056a9a56657))
* Keep promoted values out of the segment cache key ([e0747d6](https://github.com/georgeguimaraes/transmuter/commit/e0747d682031febc36b6db3390c40d4368b600fa))
* Keep the special tokens in Transmuter.Tokenizer.decode/3 on request ([6a176b3](https://github.com/georgeguimaraes/transmuter/commit/6a176b3e59bb33d94f21e39bba4b3e97c449fb5a))
* Prepare the images and the prompt of Qwen3-VL ([bcbb7bb](https://github.com/georgeguimaraes/transmuter/commit/bcbb7bbe5e3d505d92221da2b45a3c1b36016999))
* Raise Transmuter.HubError for an error status of the Hub ([6ac4d85](https://github.com/georgeguimaraes/transmuter/commit/6ac4d85d3bed7a2c7f8283a33ce12e6987afb337))
* Read the grid input name of the Qwen2-VL vision encoder from its graph ([c76a4e7](https://github.com/georgeguimaraes/transmuter/commit/c76a4e77cc2bd9689e6f1a0d2093d7d2bcf5c1c1))
* Read the Hugging Face token file and the proxy variables in Transmuter.Hub ([ab95cd1](https://github.com/georgeguimaraes/transmuter/commit/ab95cd13af48a1e6d4c07a7297040c9e25f23bac))
* Record the replaced nodes in each fused node ([9c512e1](https://github.com/georgeguimaraes/transmuter/commit/9c512e189bd69ce0aaa704fdc6093c4f0fd3e442))
* Resize images as the DETR and YOLOS image processors ([3603803](https://github.com/georgeguimaraes/transmuter/commit/36038037fe4071db9b343666952c1599a6b91d41))
* Restore the end of a chat template when truncation cuts a text ([33afb9e](https://github.com/georgeguimaraes/transmuter/commit/33afb9eb088b28283355ce0a77f7459615df07e6))
* Run Gemma 3 in image-text-to-text ([74deca8](https://github.com/georgeguimaraes/transmuter/commit/74deca8c9aaa52aa81b4c82666adfda4a1e2ebdd))
* Run images of any size in the image servings ([9b9ef01](https://github.com/georgeguimaraes/transmuter/commit/9b9ef01fd0b2808ddc3073c99e099bee9e95ecef))
* Run LLaVA in image-text-to-text ([ce9e9c3](https://github.com/georgeguimaraes/transmuter/commit/ce9e9c36ba7731fe509bba838d3f67e83558f22c))
* Run Ministral 3 in image_text_to_text ([fe9ae8a](https://github.com/georgeguimaraes/transmuter/commit/fe9ae8a7f4764e29c7e846ea1b1269a7fb49dabe))
* Run the coverage cases with EXLA and add the coverage batch corpus ([4c21805](https://github.com/georgeguimaraes/transmuter/commit/4c21805d81d1f9058b314e3fd0ebb5133e327143))
* Run the Nx attention core in chunks of query rows ([bdbdbec](https://github.com/georgeguimaraes/transmuter/commit/bdbdbec34e132b09f74c21d46f6772ca52d29ff9))
* Run the text tasks on decoders with a KV cache ([eba3a2a](https://github.com/georgeguimaraes/transmuter/commit/eba3a2a824de7e01412185f1317fc9c02b3ea36d))
* Show a progress bar for Hub downloads ([bbb5d28](https://github.com/georgeguimaraes/transmuter/commit/bbb5d281d9cbc69d6b7111311a74c2645d09670f))
* Show the graph as exported with mix transmuter.graph --plain ([ba05448](https://github.com/georgeguimaraes/transmuter/commit/ba054489048f2abfa2f38008fd72f8cdc934d581))
* Speak text with text_to_speech ([76108bc](https://github.com/georgeguimaraes/transmuter/commit/76108bcc6706000835399db320d8439163f307a2))
* Split images into tiles as the Idefics3 processor ([4c833cb](https://github.com/georgeguimaraes/transmuter/commit/4c833cb4d363123f61001d088ddcab412b1e7ecf))
* Take audio files and streams in the audio tasks ([a96771b](https://github.com/georgeguimaraes/transmuter/commit/a96771b12dc0ca3fd8320efa3e5fba13dd8933d4))
* Trace the nodes inside an If branch in the coverage divergence tools ([9bc4afc](https://github.com/georgeguimaraes/transmuter/commit/9bc4afcbb566736814a1cbb3e537939def67b15d))
* Use the cleanup value of the Python pipeline in text tasks ([361dde2](https://github.com/georgeguimaraes/transmuter/commit/361dde2720b070431e72dd4fccf909ec27d75270))
* Use the sentence_embedding output of EmbeddingGemma in text_embedding ([52a4b3f](https://github.com/georgeguimaraes/transmuter/commit/52a4b3fe8c2f5feee935ef25418f64622a7afbd0))


### Bug Fixes

* Add the exla and xla entries to mix.lock ([4189421](https://github.com/georgeguimaraes/transmuter/commit/41894217a09cb53fc6ffbc8a4d0d4ee7b098345f))
* Apply the review of the GLiNER serving ([b38de44](https://github.com/georgeguimaraes/transmuter/commit/b38de4493bf79e8ec5e369de781ad586a5856d74))
* Attention QK output mode and MultiHeadAttention key padding masks ([f31f3d1](https://github.com/georgeguimaraes/transmuter/commit/f31f3d19f6a85aa910c5d4a7cbc5b2e24e54ad16))
* Check language tokens and map unknown pieces for every caller of the tokenizer ([2d18f6b](https://github.com/georgeguimaraes/transmuter/commit/2d18f6b5413c941e4c49f7682faefb312ab41893))
* Check the image tokens of a chat and encode the Gemma 3 images in one call ([e834da3](https://github.com/georgeguimaraes/transmuter/commit/e834da39f3d480b004b2a93c0c4d16e6f7b2bdb8))
* Compile the word timestamp aligner with GraphBreaks.jit ([f41c079](https://github.com/georgeguimaraes/transmuter/commit/f41c079548aaa53ccb6540248fdc31061145943b))
* Compute the MaxRoiPool bin size with integer operations ([f497430](https://github.com/georgeguimaraes/transmuter/commit/f497430e83898e632f96d3876868bd8c2f28e98b))
* Copy a learned host value only when it follows from static values ([ae36a0c](https://github.com/georgeguimaraes/transmuter/commit/ae36a0c9281df78842ec700a22c80368504efd14))
* Correct Cast to bool, Round, IsInf, Softplus and Mod ([a8874fa](https://github.com/georgeguimaraes/transmuter/commit/a8874fa8beb3161d8dfb4a62d01d6dd4d1bb7fd7))
* Einsum with ellipsis broadcasting, diagonals and implicit output ([655d9b4](https://github.com/georgeguimaraes/transmuter/commit/655d9b47d075d25d8167b66a3ef5dfc1ec271441))
* Encode each Gemma 3 image alone and check the image token at build ([480ab32](https://github.com/georgeguimaraes/transmuter/commit/480ab32b2cfd47e45f74cd6ca9c22c2bab88d397))
* Exact integer sums for long contractions, and DynamicQuantizeLinear and DequantizeLinear edge values ([a6fb6ea](https://github.com/georgeguimaraes/transmuter/commit/a6fb6ea8be3b886054496de849dcfd0caa11c013))
* Follow GRAPHS attributes in the dependencies and the random check of a node ([4add796](https://github.com/georgeguimaraes/transmuter/commit/4add796fc268770db9bbdfee7f1902169a08b991))
* Follow ProcessorMixin and AutoProcessor for LLaVA and the other processors ([b09b1ba](https://github.com/georgeguimaraes/transmuter/commit/b09b1bac28baa7594e5cd1d2c55ebccded402c1c))
* Follow sentence-transformers for the text of text_ranking/2 ([c0d92c7](https://github.com/georgeguimaraes/transmuter/commit/c0d92c770e5d872a571a5c6301e10977f395a8ec))
* Follow the pipelines of transformers for the default max_new_tokens ([b3b4e05](https://github.com/georgeguimaraes/transmuter/commit/b3b4e05e555b6ef0351c91bbb32f1d8b66a19d7c))
* Follow the Pixtral processors of Python for alpha, do_resize and the image token ([e72bdee](https://github.com/georgeguimaraes/transmuter/commit/e72bdee135eee5bbef441769a4086f566fced03a))
* Follow the review of the cache telemetry ([72e84a6](https://github.com/georgeguimaraes/transmuter/commit/72e84a684eb9cd9680f3fea55e1fb6f6881a244c))
* Follow the review of Transmuter.EMLX.move ([1166329](https://github.com/georgeguimaraes/transmuter/commit/11663297991df0f131a10cccfeb7551bdc5daad7))
* Free the dead device buffers of each generation step ([8f5f920](https://github.com/georgeguimaraes/transmuter/commit/8f5f920095aa62fd47b55d77a9ed651c6bc7378d))
* Give 20 new tokens when max_length has the default value ([a8330d3](https://github.com/georgeguimaraes/transmuter/commit/a8330d31c1ed5c49f5a725d09de34d3190736108))
* Give each compiled segment its own EXLA disk cache file ([d3d089c](https://github.com/georgeguimaraes/transmuter/commit/d3d089c2b236cc1416274045c4324d88a4065f41))
* Give Grounding DINO the DETR resize in Transmuter.Featurizer ([469795b](https://github.com/georgeguimaraes/transmuter/commit/469795bb28e87e8514a64c0e885e319418e3d03f))
* Give the Pixtral processor the defaults of its Python classes ([7e09d29](https://github.com/georgeguimaraes/transmuter/commit/7e09d296a902b1330f569e51d8a421c9d3230335))
* Induce a break on a value that a node computed from arguments ([88f2166](https://github.com/georgeguimaraes/transmuter/commit/88f21668003a5b2cdea0a2e97a8c184defa6d803))
* Keep nearest Resize exact for integers and split the MultiHeadAttention bias by hidden sizes ([3390ee1](https://github.com/georgeguimaraes/transmuter/commit/3390ee19596d89763c118bcf1c5bc610c92be402))
* Keep the empty elements of a promoted sequence ([ed25b10](https://github.com/georgeguimaraes/transmuter/commit/ed25b10fd7e03d8aedf131fcad1854b14af857eb))
* Keep the large vision tests out of EXLA partition 2 ([af97d7f](https://github.com/georgeguimaraes/transmuter/commit/af97d7f5f6d89d0cf8626f575a18cb411c3a5197))
* Keep the MaxRoiPool bin edges exact when XLA compiles the op ([5e52729](https://github.com/georgeguimaraes/transmuter/commit/5e52729e561741152f983413726412c085156ced))
* Keep the non-tensor elements of a sequence that leaves a segment ([2b819fc](https://github.com/georgeguimaraes/transmuter/commit/2b819fc5163a0f098600f7b2304f3dc41f76edde))
* Keep the word buckets of GLiNER up to max_len ([03bafc0](https://github.com/georgeguimaraes/transmuter/commit/03bafc0c2c3e2ef08a1e716ccd1214579db16a00))
* Keep traced values out of the errors of a graph node ([28bd975](https://github.com/georgeguimaraes/transmuter/commit/28bd9755fa79c12083542ed69fdbec4e96b7370a))
* Keep values that follow only from shapes static ([cfe489d](https://github.com/georgeguimaraes/transmuter/commit/cfe489d827c73e554d437918cedc5e39d43003aa))
* Learn host values for each segment position ([10aeb22](https://github.com/georgeguimaraes/transmuter/commit/10aeb224a846a10846c68f5b1aa4db1b6af62e1b))
* Load tensors of 512 MiB and 1 GiB on OTP 27 ([7f07254](https://github.com/georgeguimaraes/transmuter/commit/7f072544c9ee525ee491eab4092ff97cc8bd4708))
* LSTM, GRU and RNN attributes: clip, input_forget, peepholes, activations and layout ([88517b9](https://github.com/georgeguimaraes/transmuter/commit/88517b974eacf65edf186c98c6157e3cfdddb895))
* MaxRoiPool memory and rounding, and MeanVarianceNormalization variance ([49508e2](https://github.com/georgeguimaraes/transmuter/commit/49508e25c2a4c3f6f08ae105a365517d30b05aeb))
* Move EMLX params to the device of the EMLX compiler ([5c780c7](https://github.com/georgeguimaraes/transmuter/commit/5c780c7be09ec8902a3fa6ecfeba7c0b5d6f80ef))
* Pack MatMulNBits weights on EMLX without host math or unused copies ([a3bc0a8](https://github.com/georgeguimaraes/transmuter/commit/a3bc0a869428461760d1f39a02809069178907f3))
* Pad on the right with a user tokenizer in all servings ([76a5b2d](https://github.com/georgeguimaraes/transmuter/commit/76a5b2d140fb2ebda3edd1cf6b39e7c007f193bd))
* Pad with wrap and negative pads, scatter reductions and empty sizes ([f9ec1bb](https://github.com/georgeguimaraes/transmuter/commit/f9ec1bbddcca59c72f78eaf46ebfca85023a0edb))
* Pass the random key to compiled models ([08edd66](https://github.com/georgeguimaraes/transmuter/commit/08edd66945738fe1c7fd440c6552a638e4ee9214))
* Pool and ConvTranspose padding with auto_pad, dilations and output_shape ([e2ec096](https://github.com/georgeguimaraes/transmuter/commit/e2ec096e073eaed286d8d9fa3b68151cb50c2640))
* Put the large text tests in one Transmuter.TextLargeModelTest module ([9fe0384](https://github.com/georgeguimaraes/transmuter/commit/9fe03847698a7693a64f4928539509a932adaf05))
* Raise input errors of audio and generation in the caller ([19f058c](https://github.com/georgeguimaraes/transmuter/commit/19f058c9c14fb5ac1e0bcb13ba87a9c4ca207efa))
* Raise when an op reads one value from an input with several ([be701e7](https://github.com/georgeguimaraes/transmuter/commit/be701e7d22a75e2b5a4c93b3b0d1b630dc9aea68))
* Read product axes and [@op](https://github.com/op)_types lists in the coverage harness ([e36be9b](https://github.com/georgeguimaraes/transmuter/commit/e36be9bfc66a740d00a70d9390e067ed145d7c95))
* Read the fc3 and zero point inputs of MoE and QMoE ([3071491](https://github.com/georgeguimaraes/transmuter/commit/3071491de0472b3cb10c76049736c13286f81f1d))
* Read the tokenizers of the VITS and SpeechT5 exports ([1a4a9f8](https://github.com/georgeguimaraes/transmuter/commit/1a4a9f885d35af99234289d514f323eb52c0b7f9))
* Reduce empty axes, shift exclusive cumulative ops and sort unsigned TopK ([7b11dfb](https://github.com/georgeguimaraes/transmuter/commit/7b11dfbb674a530b882bcc0fb9fd3229f7b75b86))
* Reject a subgraph output that the subgraph does not compute ([f92710a](https://github.com/georgeguimaraes/transmuter/commit/f92710ac8b703a6ea706ac247ccad43b759bf2c4))
* Remove a stray conflict marker from the op fixture script ([da7aecc](https://github.com/georgeguimaraes/transmuter/commit/da7aecc4c570874df1887ca8c923a4cc484546ae))
* Remove the eager marks of segment positions ([152af7f](https://github.com/georgeguimaraes/transmuter/commit/152af7fb4e543880ffffb339e7d19627a321f992))
* Remove the memo of real breaks and upload only promoted values ([b3ffbca](https://github.com/georgeguimaraes/transmuter/commit/b3ffbca20d2a0248e49b6400fe0483d738993f50))
* Resize axes, roi and integer inputs, and GridSample reflection and nearest ties ([fe124e1](https://github.com/georgeguimaraes/transmuter/commit/fe124e10be7afed1b2824163916b3c2ab1d4cf87))
* Restore the suffix on each row of the largest length, as sentence-transformers ([c70d61d](https://github.com/georgeguimaraes/transmuter/commit/c70d61d7dd9db1ac36d857b1ef3f4945edab06fd))
* Retry a transient error of the Hub API when no metadata is saved ([d612e32](https://github.com/georgeguimaraes/transmuter/commit/d612e32d99600b306caccda2473dfc956accae0a))
* Run a long Loop over a large folded value as a while loop ([e80947d](https://github.com/georgeguimaraes/transmuter/commit/e80947d62476a65249975b7e43a622699c725baf))
* Scatter 64-bit integers on the EMLX GPU ([6ad9dcb](https://github.com/georgeguimaraes/transmuter/commit/6ad9dcb7a4577607d1b719cefe3e648fc15bbe05))
* Share the test backend with the coverage scripts and make their sums exact ([5dd033d](https://github.com/georgeguimaraes/transmuter/commit/5dd033d6114ae51a957a2d4e89e76df105bc5ac7))
* Split a large scope of the graph view into groups of equal size ([b4500a8](https://github.com/georgeguimaraes/transmuter/commit/b4500a8136d8df25315ccd3efeeca6dc3c1231b5))
* Stop the long-form Whisper loop when the seek does not move ([59b1020](https://github.com/georgeguimaraes/transmuter/commit/59b10202d89d3e3b6bb4bdef0562b1c9c3523602))
* Subgraph initializers get compute_type, Bernoulli draws in f32, and MultiHeadAttention reads its bias ([dd6884b](https://github.com/georgeguimaraes/transmuter/commit/dd6884b7372b7f68a622d7a744897a18dd25796d))
* Take the default resample of the image processor class ([5e6cc3d](https://github.com/georgeguimaraes/transmuter/commit/5e6cc3d5cf89862e10b918488f49b32157b62d81))
* Take the generation settings from config.json without generation_config.json ([f50484a](https://github.com/georgeguimaraes/transmuter/commit/f50484aae83d0a918f8c3716072faf632441cb6f))
* Turn off the compile cache of EXLA for compiled segments ([547e415](https://github.com/georgeguimaraes/transmuter/commit/547e415f10522c4ccac9ef101c4ec8ba64e5279a))
* Update find_divergence.exs for the current run_nodes and integer sums ([09ec23e](https://github.com/georgeguimaraes/transmuter/commit/09ec23ee02a1975795244d972a267ea6af788885))
* Use the clone flag of cp only on macOS in record_references.py ([09113e8](https://github.com/georgeguimaraes/transmuter/commit/09113e8d01da6b2fb88e0dd657656a4d50beea13))


### Miscellaneous

* Add a bench for SpeechT5 text to speech ([b2b7bc5](https://github.com/georgeguimaraes/transmuter/commit/b2b7bc563c892e4cbab240d3279ea4766d09198e))
* **ci:** Pin georgeguimaraes/workflows to v1.0.1 ([09e8ea1](https://github.com/georgeguimaraes/transmuter/commit/09e8ea1c9f7a9f5021e3d8ed17349c1313b7340a))
* **ci:** Pin GitHub Actions to commit SHAs ([f0bfdba](https://github.com/georgeguimaraes/transmuter/commit/f0bfdbaf4c5c189b21677c77c077a6ff73e4f6cd))
* Run the SpeechT5 bench on EXLA or EMLX ([f1b0e3a](https://github.com/georgeguimaraes/transmuter/commit/f1b0e3ac578ee928e61ac6770d8fe41402f83d02))
* Update castore to 1.0.22 ([2df1a7e](https://github.com/georgeguimaraes/transmuter/commit/2df1a7e92169afbb5cfdbd287226780bea29f7f7))
* Update otera to 0.2.0 ([244dedf](https://github.com/georgeguimaraes/transmuter/commit/244dedf332c481f889d188b1fa16c0ca0edbf503))


### Documentation

* Add LLaVA-Interleave to the README ([d168eae](https://github.com/georgeguimaraes/transmuter/commit/d168eaedbe745917dd94162eb95ebe8fb9eef8d4))
* Add Qwen2.5-VL to the image-text-to-text docs and the README ([f8773c1](https://github.com/georgeguimaraes/transmuter/commit/f8773c10bf88bf880a20c5533caebec9bdfcb141))
* Add the coverage of Apertus, Qwen3-MoE, GPT-J, Falcon and BigBird ([8728f40](https://github.com/georgeguimaraes/transmuter/commit/8728f40ba9a424f16d6e4a9af88dfd401fc3f629))
* Add the Gemma 3 results to the README ([4f5e48d](https://github.com/georgeguimaraes/transmuter/commit/4f5e48d366c1ed02797dd8de8a6259c011bc9214))
* Add the Ministral 3 results to the README ([977b87f](https://github.com/georgeguimaraes/transmuter/commit/977b87fc0cdcbd69350ef8ff408a59d46e0fcaad))
* Add the Qwen3-VL results to the README ([b5dcc6c](https://github.com/georgeguimaraes/transmuter/commit/b5dcc6c3b72ea9f35ba9aa82b549345ca3947b1e))
* Describe file and stream input of the audio tasks ([9af9477](https://github.com/georgeguimaraes/transmuter/commit/9af9477443c970c543058f6afd5f652413961a9a))
* Describe the channel-attention scale of the Florence-2 export in the README ([b22eda4](https://github.com/georgeguimaraes/transmuter/commit/b22eda43189d656b16973035c9d74c86addfbe87))
* Document Qwen2-VL in image_text_to_text ([5c81fcb](https://github.com/georgeguimaraes/transmuter/commit/5c81fcb14c8b38d3f86c1f3fcd8e5d8431f751f4))
* Document why q8 outputs differ from ONNX Runtime ([3f70fee](https://github.com/georgeguimaraes/transmuter/commit/3f70feeb3c6c22928fe879909827d743f4cc7cfa))
* Explain only the falcon int8 difference and name the x86_64 JIT ([f5be2c5](https://github.com/georgeguimaraes/transmuter/commit/f5be2c50fde069131b7985f564f6d9f977c3cedb))
* Explain TF32 on NVIDIA GPUs with EXLA ([f8f38f2](https://github.com/georgeguimaraes/transmuter/commit/f8f38f2cd6eda8b8bac727d6a3c095cab4daaf33))
* Explain the slovak-gpt-j int8 difference ([b9149a8](https://github.com/georgeguimaraes/transmuter/commit/b9149a877261271451085b57135e3e5a094eb363))
* Give the models and the docs link of each task in the README ([44c7cf0](https://github.com/georgeguimaraes/transmuter/commit/44c7cf09682197fd5fe8e6cd30be34aa141f19d0))
* Give the variants of Qwen3-VL that match ONNX Runtime, and the tolerance of its test ([39dbc28](https://github.com/georgeguimaraes/transmuter/commit/39dbc28985595001583f7d468aef9a82caa54b3b))
* List the tasks of the README by module ([2578ab5](https://github.com/georgeguimaraes/transmuter/commit/2578ab53cc9a663180d448c8ae8e6f39f7cfaafa))
* List Transmuter.Vision.DepthEstimation in the internal modules ([94ccf97](https://github.com/georgeguimaraes/transmuter/commit/94ccf97fc83b40fa47a51d17643be9dec25201d5))
* Move the Kokoro section of the README to the Speech and Audio guide ([e650266](https://github.com/georgeguimaraes/transmuter/commit/e650266b911821dc038ecbc583a9f3ecfb5874a6))
* Name SigLIP and SigLIP2 in the image tasks of the README ([02683b6](https://github.com/georgeguimaraes/transmuter/commit/02683b687432ddb043133fb0b386adc4b65eb19a))
* Name the backend and the device of the Ministral 3 coverage run ([e2d8daa](https://github.com/georgeguimaraes/transmuter/commit/e2d8daa8894289d816e7f0a6b522f437267a22f8))
* Record the Gemma 4 real-prompt check and the arm64 falcon result ([da3f623](https://github.com/georgeguimaraes/transmuter/commit/da3f623a34ff73f7843585a62d93372795dbe4e8))
* Say how GLiNER offsets follow a word without tokens ([82d8d8a](https://github.com/georgeguimaraes/transmuter/commit/82d8d8a48bebbe3d3f927eb42748a2e2e4feaa21))
* Say that dynamic 8-bit quantization depends on the batch ([87e8eca](https://github.com/georgeguimaraes/transmuter/commit/87e8eca1594eef11d4149305edf5e6f18f4aa8e0))
* Say that the first calls can compile again while the plan learns host values ([b9042a3](https://github.com/georgeguimaraes/transmuter/commit/b9042a33a280c85811530a5e67617a93b20a4735))
* Say that the Qwen2-VL vision encoder compiles for each image size ([7727d8f](https://github.com/georgeguimaraes/transmuter/commit/7727d8f5bebb7b07f66884f239928c200694cd70))
* Separate the falcon and GPT-J int8 notes and name the reference machine ([5670a50](https://github.com/georgeguimaraes/transmuter/commit/5670a50558bd85b703ccb058fded99438c083144))
* Show the graph view in the README with a screenshot of Kokoro ([4dac7aa](https://github.com/georgeguimaraes/transmuter/commit/4dac7aa4349b798c901a2de19c08346a4a167418))


### Code Refactoring

* Clean up MoE, dead code and unclear errors in the ops ([5538da6](https://github.com/georgeguimaraes/transmuter/commit/5538da6022d489930a1db15112a24f1f37e167f7))
* Give back the input of each row of a generation serving ([cd81b05](https://github.com/georgeguimaraes/transmuter/commit/cd81b055748aac3f5a0e7d6eed187595a841e8b7))
* Move the lookup of sentence-transformers files to Transmuter.Repo ([3298ac0](https://github.com/georgeguimaraes/transmuter/commit/3298ac07867f4afaf1767e8a8e26d54b0ef9d829))
* Put the placement decision of run_nodes in one function, with a recorder ([7fdb2ba](https://github.com/georgeguimaraes/transmuter/commit/7fdb2bab6ad265d0346e4129bbc0d84e187e2133))
* Raise on a speech-to-text row without its stride ([9ae406d](https://github.com/georgeguimaraes/transmuter/commit/9ae406dc3e35f40f7ca647f620ca8e718730ea29))
* Read the window attributes of convolutions and pools once ([8f7a261](https://github.com/georgeguimaraes/transmuter/commit/8f7a261936272421fb6f2070cf1a3257c31f7ee4))
* Select the grid input of the Qwen2-VL encoder by its name ([f59eac5](https://github.com/georgeguimaraes/transmuter/commit/f59eac581b9d1e2f91e6db62f5647245c80648e3))
* Share one attention core between the attention ops ([b09079c](https://github.com/georgeguimaraes/transmuter/commit/b09079cbc31c038c40b7b701380f0cae1e2d9ff6))
* Share the input and axis helpers of the ops ([eaf0484](https://github.com/georgeguimaraes/transmuter/commit/eaf0484c83fe90465c79383394e861cc603dc10e))
* Share the max_length and image size rules of the tasks ([bb0a9ca](https://github.com/georgeguimaraes/transmuter/commit/bb0a9ca3a2a449517af64d8800317abe04099dbd))
* Split the Nx path of AttentionCore from the kernel path ([54bd629](https://github.com/georgeguimaraes/transmuter/commit/54bd629bc8d40802b4a9ae02fe1aa251c0b4adfc))
* Unpack and dequantize packed weights in one module ([6e6a34f](https://github.com/georgeguimaraes/transmuter/commit/6e6a34f3f6a6410a850f2b29fa10b523515a9418))


### Tests

* Add the ONNX Runtime reference of Ministral 3 to the reference script ([763f79e](https://github.com/georgeguimaraes/transmuter/commit/763f79e7f8c783ccd7fc28d332fd58e1c9bc064f))
* Add the Qwen2.5-VL references and tests of image_text_to_text ([f33bb5e](https://github.com/georgeguimaraes/transmuter/commit/f33bb5eb879922f4ddbe9035920abf7ae58e0a33))
* Check a Qwen3-VL chat with two images against ONNX Runtime ([0fe4082](https://github.com/georgeguimaraes/transmuter/commit/0fe40824083cdc6bbcd82fb629ef916e73a5e4c6))
* Check eager segments and real breaks after a retry ([5a524f5](https://github.com/georgeguimaraes/transmuter/commit/5a524f5996901705f8d96ad8ee81cc54b3bc5712))
* Check host values for each segment position ([4bda697](https://github.com/georgeguimaraes/transmuter/commit/4bda69745eedc0163f0cb27b88163d1d13c5c561))
* Check image-text-to-text with a tiny Gemma 3 against ONNX Runtime ([dfc1b86](https://github.com/georgeguimaraes/transmuter/commit/dfc1b86cab202d6d9321bad1c21a6d873e9e63c4))
* Check image-text-to-text with Gemma 3 4B against ONNX Runtime ([983b802](https://github.com/georgeguimaraes/transmuter/commit/983b802b8b67eba2466ae77cc45b953e894e6cf8))
* Check image-text-to-text with Ministral 3 against ONNX Runtime ([be5e1d7](https://github.com/georgeguimaraes/transmuter/commit/be5e1d7a15bb0147a8a0008148ba04a9b309afd0))
* Check image-text-to-text with Qwen3-VL against ONNX Runtime ([58f1389](https://github.com/georgeguimaraes/transmuter/commit/58f1389d0b634e869bdf48628437c3cbad0e3a51))
* Check real break records and host values of device data ([e2e0326](https://github.com/georgeguimaraes/transmuter/commit/e2e032652d85d589921d3633f141d3367e41baec))
* Check that a GLiNER text without words gives no entities ([52c8911](https://github.com/georgeguimaraes/transmuter/commit/52c89115416639605bcdc3b1ed96cf2f5e964b0a))
* Check that a scatter on device data keeps positions as arguments ([e9b50b2](https://github.com/georgeguimaraes/transmuter/commit/e9b50b2f6c5aa035d2908aca217fed8ec189418f))
* Check the batches of a list, and a list with a stream ([692e4fb](https://github.com/georgeguimaraes/transmuter/commit/692e4fb5d756c439a11a9d24aa08020304ef0f60))
* Check the segment key for promoted positions ([d6839ec](https://github.com/georgeguimaraes/transmuter/commit/d6839ecca85c0af55c1001d05943b3e3ad8ab5a5))
* Check the type of the segmentation masks ([09e3bd3](https://github.com/georgeguimaraes/transmuter/commit/09e3bd334aaa7889300d953b86a3896c0acd0be7))
* Compare the Gemma 3 processor with Python transformers ([0d046e5](https://github.com/georgeguimaraes/transmuter/commit/0d046e585e7148dfe070bc41c72233767f98fb55))
* Give the TrOCR batch test a second line of handwriting ([990cac1](https://github.com/georgeguimaraes/transmuter/commit/990cac16dea754cad6a2e678a95109162551c230))
* Limit EMLX.CompileCache to 128 closures in the tests ([26ee642](https://github.com/georgeguimaraes/transmuter/commit/26ee6420ec9a66df24cefda17aeccc484695b378))
* Limit the MLX buffer cache of EMLX test runs to 1 GB ([f0ee1fe](https://github.com/georgeguimaraes/transmuter/commit/f0ee1fe90204778ce81376f23ddabcd306bd07e8))
* Run the LLaVA-Interleave chats alone and in a batch with one serving ([4260400](https://github.com/georgeguimaraes/transmuter/commit/426040078f77bdd6c17f6829f12029f46d03660c))
* Run the SmolVLM test only on local machines ([a1946c6](https://github.com/georgeguimaraes/transmuter/commit/a1946c6e6e306df7fe37ebd8e1eafa94b29d1b12))
* Run the SpeechT5 test only on local machines ([dbfd715](https://github.com/georgeguimaraes/transmuter/commit/dbfd715f226aa80afc766e4397ddd1aa565afc00))
* Select the test backend with TRANSMUTER_TEST_BACKEND ([dcb4f1c](https://github.com/georgeguimaraes/transmuter/commit/dcb4f1ce9fe8b8e297ccd46c899d6ef56fc98d3d))
* Tag the tests that need the Hub, and one smoke test of each pipeline ([25cc724](https://github.com/georgeguimaraes/transmuter/commit/25cc724dd7c4e7b56f48201017cf6942b0a0ae50))
* Test mask generation with the SAM 3 tracker ([4df034c](https://github.com/georgeguimaraes/transmuter/commit/4df034c4788cdba0c13bfdab7839047655aebef7))
* Test that Apertus generates the greedy text of ONNX Runtime ([3de750a](https://github.com/georgeguimaraes/transmuter/commit/3de750afef90511819e53d891a55405798300db0))


### Continuous Integration

* Cache the MLX archive in the EXLA jobs ([355f08f](https://github.com/georgeguimaraes/transmuter/commit/355f08f4769b9108ff4e5ab906b05991ef950511))
* Download the MLX archive with curl in the emlx job ([90c8876](https://github.com/georgeguimaraes/transmuter/commit/90c887619f5fccadcac2251979249af0bb0e74d3))
* Download the MLX archive with curl in the EXLA jobs ([4992488](https://github.com/georgeguimaraes/transmuter/commit/4992488eeb892009203fe28a561b288296e1818e))
* Download the release files of the deps with curl ([0ec55c0](https://github.com/georgeguimaraes/transmuter/commit/0ec55c075ae635e2f3e0fa162c5ab6508e0cfe4d))
* Download the test models without a model cache ([6772f66](https://github.com/georgeguimaraes/transmuter/commit/6772f665ce6d6d39c577c057cf5f88c67dbee508))
* Give each slow EXLA module its own partition ([cc32096](https://github.com/georgeguimaraes/transmuter/commit/cc32096ddc0ea2ce1d3da39fd51c51108d9af1a1))
* Install OpenBLAS from cached packages ([de153b0](https://github.com/georgeguimaraes/transmuter/commit/de153b01a7418d477768832afe2d8eb76ace8837))
* Keep the checksum of the MLX archive in the cache, and fix a README link ([6c9551e](https://github.com/georgeguimaraes/transmuter/commit/6c9551e09643a2d2b6796f52542c6143c5be0d12))
* Put the slowest EXLA tests in their own partitions ([f1dd18d](https://github.com/georgeguimaraes/transmuter/commit/f1dd18d9df3f497843a4a6870d46e5642e8b9814))
* Record the state of a stuck EMLX call in the EMLX job ([90c1f60](https://github.com/georgeguimaraes/transmuter/commit/90c1f60fd37285e22e6702177cdfb205db36e587))
* Run all tests on EXLA, and the fast tests on EMLX on the Metal GPU ([d168550](https://github.com/georgeguimaraes/transmuter/commit/d168550619d6983bffe02b62c541e6b6fc5e4ad3))
* Run Credo in the test environment ([8613a88](https://github.com/georgeguimaraes/transmuter/commit/8613a88832213efea6c5f448aa40637da7c0adee))
* Run the tests on EXLA on the CPU ([08d30cc](https://github.com/georgeguimaraes/transmuter/commit/08d30cc460aa1ebe3c459b84f082660f9269c3c4))
* Run the tests one at a time ([c095e2e](https://github.com/georgeguimaraes/transmuter/commit/c095e2e35f715ab98f64cacd512a3d35fc986162))
* Run the vision tests in EXLA partition 2 ([d67ea42](https://github.com/georgeguimaraes/transmuter/commit/d67ea427319be98e235c15a216c8ba8c78155a20))
* Show the slowest EXLA tests and modules in each partition ([c8188d5](https://github.com/georgeguimaraes/transmuter/commit/c8188d526b695ad470a4b343d5f15fbe501628b4))
* Split the EXLA tests into 17 partitions by test time ([8b8b49c](https://github.com/georgeguimaraes/transmuter/commit/8b8b49c5fa64d7e215b89e0aeacdb4536979de91))
* Split the EXLA tests into 3 partitions ([eea8217](https://github.com/georgeguimaraes/transmuter/commit/eea8217604b83a74144d7113d4efd134e0bac550))


### Performance Improvements

* Align all ROIs of a sampling grid in one pass ([90dc636](https://github.com/georgeguimaraes/transmuter/commit/90dc6368146574ededb0e6a69e1cc5f0eab892a8))
* Build large folded values on the device in a traced function ([6398a11](https://github.com/georgeguimaraes/transmuter/commit/6398a1164b83fbe7f0f11a4cf06065a64f8bc86b))
* Build the constants of eager operators on the backend of the model ([613836b](https://github.com/georgeguimaraes/transmuter/commit/613836b5def449a53ffb22b341c6c7293633fe83))
* Compute patch embeddings as one matrix product ([508b50f](https://github.com/georgeguimaraes/transmuter/commit/508b50f35e3340b3afb78f3f81e67bd982cc6164))
* Compute TopK of one value as an arg reduction ([c3b7feb](https://github.com/georgeguimaraes/transmuter/commit/c3b7feb870380b88f10e31c410561235d736240d))
* Convert half-precision params to compute_type on the backend ([4ab1841](https://github.com/georgeguimaraes/transmuter/commit/4ab1841520bfe325117a4206626ffeb8afa3a1b0))
* Dequantize MatMulNBits weights once at load on every backend ([22b8c23](https://github.com/georgeguimaraes/transmuter/commit/22b8c2334fcb3a506252986fe4513a23d039efdc))
* Dequantize MatMulNBits weights once on the EMLX CPU ([06e63dd](https://github.com/georgeguimaraes/transmuter/commit/06e63ddf24192800f174d07eb82214a84737220d))
* Digest each static value of a graph segment once per call ([78d4d3a](https://github.com/georgeguimaraes/transmuter/commit/78d4d3a4355d4dddd22608e724926001d7452e06))
* Draw random values without while loops on EMLX ([467f04a](https://github.com/georgeguimaraes/transmuter/commit/467f04a690dc6fe4d92e3d9cb53c094728020d2b))
* Fold each static node once per call ([6819e56](https://github.com/georgeguimaraes/transmuter/commit/6819e56b842f01b972782332df6ee97a40ce85be))
* Free the file binary of a model after a backend takes its params ([c1a7f9c](https://github.com/georgeguimaraes/transmuter/commit/c1a7f9cf90e332235691bb370b0623b3b684ed33))
* Fuse attention cores with a Reshape pair after the softmax ([85f9199](https://github.com/georgeguimaraes/transmuter/commit/85f91998de8a70375e95d1495af187f0ca9dbb36))
* Fuse the attention core of GPT-2 exports ([ac64e7d](https://github.com/georgeguimaraes/transmuter/commit/ac64e7dc7e6f440db28152255afaa6476be83acf))
* Give the servings only the model outputs that they read ([9bd4934](https://github.com/georgeguimaraes/transmuter/commit/9bd493492e58d830ce0a5e80b69a5dfc948f7f42))
* Give the static inputs of a traced node to the trace as literals ([9892eb9](https://github.com/georgeguimaraes/transmuter/commit/9892eb9c671b735ccf6715aa76d6a71a078933fe))
* Keep MatMulNBits weights packed for blocks of a multiple of 128 ([b774000](https://github.com/georgeguimaraes/transmuter/commit/b7740007052cda7e938a1e1bfb8ee87d4d6991fc))
* Keep the outputs of Shape and Size static in eager graph segments ([f0e419b](https://github.com/georgeguimaraes/transmuter/commit/f0e419b4ac8a7e3fc378ccaa04eebfad0021ca15))
* Key the fold memo on the value of a tensor attribute ([1ba4ab0](https://github.com/georgeguimaraes/transmuter/commit/1ba4ab033005bf0ba2e5f6d6794675a6d3fef71c))
* Make large Constant nodes and subgraph initializers params ([fa49973](https://github.com/georgeguimaraes/transmuter/commit/fa4997307a9d2f31b45f294cac50c6fb88270963))
* Make the outer values of a break node static ([bfd749b](https://github.com/georgeguimaraes/transmuter/commit/bfd749bf8d77a49897b3ffb81e0d0a55a80353d1))
* Move static values with more than 4096 elements off the host ([c83a566](https://github.com/georgeguimaraes/transmuter/commit/c83a566ae25aa6d70df44c62224cc93a170f45df))
* Normalize instances and groups with the EMLX layer norm kernel ([c8fca83](https://github.com/georgeguimaraes/transmuter/commit/c8fca83d741316d5a68284ee788ef20a71a4561e))
* Pad the head size of attention to a fused MLX kernel, or run the Nx core in chunks ([f0f3e11](https://github.com/georgeguimaraes/transmuter/commit/f0f3e11de8b44bd676c834c5d0aaf65f84ff0dc6))
* Read external initializers when they move to the backend ([d92ed6e](https://github.com/georgeguimaraes/transmuter/commit/d92ed6eb0e076e574267ccf166b8d68f903731b3))
* Resize by an integer scale from shifted copies of the input ([b851eee](https://github.com/georgeguimaraes/transmuter/commit/b851eee37bc73d5b91cc839071f39bd49e8fa349))
* Run attention cores with the heads in the batch as one kernel ([8611b62](https://github.com/georgeguimaraes/transmuter/commit/8611b623aab03ce77ad5deb8e3e9a356de49a902))
* Run every expert on every token when MoE routes many tokens ([f1501d7](https://github.com/georgeguimaraes/transmuter/commit/f1501d731c12afe5f9cf244b8a3a8e41042cb863))
* Run the fused normalization and attention kernels in f16 and bf16 ([0c7ffc3](https://github.com/georgeguimaraes/transmuter/commit/0c7ffc3e9159069dc54f1d817e9e5e96ecfee171))
* Trace each graph segment once ([0c8aa3e](https://github.com/georgeguimaraes/transmuter/commit/0c8aa3e08ed27f80789eb675bda3a9bd70ae739f))
* Trace graph segments from the plan of the call ([d44f99d](https://github.com/georgeguimaraes/transmuter/commit/d44f99dc042a692dd54622b2b7aaa952d6ef5751))
* Write the GroupQueryAttention cache with one select ([5f98528](https://github.com/georgeguimaraes/transmuter/commit/5f98528b9f3c5b7804b962a9bd75b802aea05b09))

## [1.0.1](https://github.com/georgeguimaraes/transmuter/compare/v1.0.0...v1.0.1) (2026-10-20)


### Bug Fixes

* Let concurrent downloads of one Hub file succeed ([8900c12](https://github.com/georgeguimaraes/transmuter/commit/8900c1247df60378e968f2e334159eabe58c6590))


### Continuous Integration

* Save the model cache only when the cached models change ([24462a1](https://github.com/georgeguimaraes/transmuter/commit/24462a183fcb903daa299c8f89eed77b8f7b2e85))

## [1.0.0](https://github.com/georgeguimaraes/transmuter/compare/v0.2.0...v1.0.0) (2026-10-20)


### Features

* Add image servings in Transmuter.Vision ([0295431](https://github.com/georgeguimaraes/transmuter/commit/0295431959177c7b433180497c010a6831289ea0))
* Add speech-to-text with Whisper ([a5e93dc](https://github.com/georgeguimaraes/transmuter/commit/a5e93dced04f75d6c87e503b487f6422b1bbb439))
* Add text-to-text generation for encoder-decoder models ([de0f08d](https://github.com/georgeguimaraes/transmuter/commit/de0f08d6856148ac182d08be4132fb5c9f104665))
* Add zero-shot classification and question answering servings ([d5ebf37](https://github.com/georgeguimaraes/transmuter/commit/d5ebf370b9c9c6d58795f98b10767f1ce4172ea9))
* Generate for a batch of inputs ([36d7246](https://github.com/georgeguimaraes/transmuter/commit/36d72461dda628e23d2fff7a916a2899c38d947f))
* Let one input of a text serving give more than one row ([1cff559](https://github.com/georgeguimaraes/transmuter/commit/1cff55952b240353040ebb15fcdb53563c8e705a))
* Render chat templates with Otera ([2f1189e](https://github.com/georgeguimaraes/transmuter/commit/2f1189ee41c63ecbea2a099f37d45173002df0db))
* Run half-precision exports in native f16 by default ([8693d6b](https://github.com/georgeguimaraes/transmuter/commit/8693d6b8231a440b565ac01734cc57c29ce4a1aa))
* Stream the tokens of generation ([f922a7d](https://github.com/georgeguimaraes/transmuter/commit/f922a7d549dd1e56bb7bd4afe9d2237b7ac036ee))
* Transcribe long audio with Whisper and give timestamps ([516996b](https://github.com/georgeguimaraes/transmuter/commit/516996b30c25cfccab91661c54ee6980053c1a00))


### Bug Fixes

* Add the Otera changes that commit 2f1189e did not include ([489baf8](https://github.com/georgeguimaraes/transmuter/commit/489baf89af95ce1529b657f11505493fc26384c9))


### Miscellaneous

* Release 1.0.0 ([6a53633](https://github.com/georgeguimaraes/transmuter/commit/6a53633185e4939b6cfe610b7367421b2ba8660e))
* Update protox to 2.1 and remove decimal ([790b843](https://github.com/georgeguimaraes/transmuter/commit/790b843e3ee1ab15c86c936f53ff0beb33dd6c7b))


### Documentation

* Correct the claims that recent changes made out of date ([9d25e8a](https://github.com/georgeguimaraes/transmuter/commit/9d25e8a9fce3131d81963eb5b0788d330c8c295a))
* Give the measured drift of the Qwen2-VL vision encoder in native f16 ([dd97638](https://github.com/georgeguimaraes/transmuter/commit/dd976385be60e44a3b17b0cd388a870f92d4952b))
* Point the getting started guide to the servings ([5f76652](https://github.com/georgeguimaraes/transmuter/commit/5f766525e4514b3f68341188f7c3ddf9c0fd5e2b))
* Say that the grow mode compiles each cache length ([64f1fea](https://github.com/georgeguimaraes/transmuter/commit/64f1feae4e6f6b77f6ceed2c2ce7edef04b1a0b3))


### Code Refactoring

* Move the generation loop into Transmuter.Generation ([e18be59](https://github.com/georgeguimaraes/transmuter/commit/e18be592b0d37d05618b557de63d83b102624ebf))


### Tests

* Give the concurrent streams test 60 s on slow runners ([3f3999c](https://github.com/georgeguimaraes/transmuter/commit/3f3999c83fe2758ea940c54ce3190df39879b869))


### Performance Improvements

* Build the large host tensors of a request from binaries ([43bfbe4](https://github.com/georgeguimaraes/transmuter/commit/43bfbe4e78af80d2ec54b41079659bb0a97fd9cf))
* Compile a graph segment from the templates of its arguments ([4568251](https://github.com/georgeguimaraes/transmuter/commit/456825102c18ae01b9f13d1f74798c5d72d04a73))
* Compile each cache length of the grow mode ([bf85c93](https://github.com/georgeguimaraes/transmuter/commit/bf85c930aa6594b7073b404af8b04beba211f86e))
* Find the arguments of a graph segment in one pass ([f985617](https://github.com/georgeguimaraes/transmuter/commit/f985617cfe2f13988e8bda13d43610c2f1aa3672))
* Fuse the normalizations and attention cores that exports write as separate operators ([5e1ffea](https://github.com/georgeguimaraes/transmuter/commit/5e1ffea6fc4ff2fcd35524df6b4aad91f96a7252))
* Keep the batch functions of a serving in persistent_term ([473e816](https://github.com/georgeguimaraes/transmuter/commit/473e816c00a2f818a33bfaaffb02085bd238191f))
* Keep the compiled closure of a graph segment small ([c0ff088](https://github.com/georgeguimaraes/transmuter/commit/c0ff0885789f21554aebfcd7779a33ce78461d29))
* Keep the compiled segments of a graph in persistent_term ([a738a87](https://github.com/georgeguimaraes/transmuter/commit/a738a87707e638f61fa1f4b10cac998c260b9428))
* Make the empty KV cache on the device ([1abfac6](https://github.com/georgeguimaraes/transmuter/commit/1abfac65eeb510ea14588d61dfd055d957488168))
* Run the attention core as a fused EMLX kernel ([babf726](https://github.com/georgeguimaraes/transmuter/commit/babf726b40c795297d71d1fafd0beae708e1c499))
* Run the normalization operators as fused EMLX kernels ([65b8265](https://github.com/georgeguimaraes/transmuter/commit/65b8265bdf7730dc599384fd25b2bfc611801af4))
* Start each generation task with a heap of 2 MB ([0bafca2](https://github.com/georgeguimaraes/transmuter/commit/0bafca2a60a9ee97ff18f5139a3699a20f5d6a73))
* Write the appended KV cache rows in one compiled call ([864e81a](https://github.com/georgeguimaraes/transmuter/commit/864e81a880bb1e68d3d8238672ef644578d7fdf9))

## [0.2.0](https://github.com/georgeguimaraes/transmuter/compare/v0.1.1...v0.2.0) (2026-10-19)


### Features

* Add chat templates and text generation ([089cb95](https://github.com/georgeguimaraes/transmuter/commit/089cb959dee1605f97e4e6aed1a33302da1113ab))
* Add com.microsoft MoE and QMoE operators ([9b5d562](https://github.com/georgeguimaraes/transmuter/commit/9b5d56299c3c51be1f0b8e0e0a3fcb0177fc0e7a))
* Add text task servings with a tokenizer ([97e7157](https://github.com/georgeguimaraes/transmuter/commit/97e715730e361fd167bbc4f7dac1f29f5b404404))
* Choose the compute type in find_divergence.exs ([83ac43c](https://github.com/georgeguimaraes/transmuter/commit/83ac43c1e60c6c44985284f37e5c2ed56a79caa3))
* Emit telemetry events for load, compile, run and graph breaks ([eb33cce](https://github.com/georgeguimaraes/transmuter/commit/eb33cce3a8d1bdc6e03d5063c0db4a9af33e5966))
* Load FP8 tensors ([ab71f57](https://github.com/georgeguimaraes/transmuter/commit/ab71f57e175451246c50ed827b68bc6e77faa5f9))
* Read the files and variants of a model repository ([1a9a042](https://github.com/georgeguimaraes/transmuter/commit/1a9a0424425dd83225025383c8e14584cecfc565))
* Set the divergence threshold in find_divergence.exs ([a583afa](https://github.com/georgeguimaraes/transmuter/commit/a583afaf3b39aef2f94efe3cf0017a5266f369f2))


### Bug Fixes

* Keep Hub errors out of the cache and work offline ([6b649ab](https://github.com/georgeguimaraes/transmuter/commit/6b649ab4b5e8d5bc431bbfccfcd1f5574efd28cc))
* Read external data in Constant values and subgraphs ([0f907e4](https://github.com/georgeguimaraes/transmuter/commit/0f907e4ff0933e31e81d507d8a7c49650176ac97))
* Report the cases that run_cases.py skips ([bf00308](https://github.com/georgeguimaraes/transmuter/commit/bf0030870289a137ec1153610fad9ea95214e1d1))
* Run half-precision exports in f32 by default ([d035284](https://github.com/georgeguimaraes/transmuter/commit/d035284557d68f9c5c1d761ff535f78ee19c51d5))
* Run If, Loop and Scan nodes in find_divergence.exs ([7f13ded](https://github.com/georgeguimaraes/transmuter/commit/7f13ded94715a314c6a49b219d374cc402053115))


### Miscellaneous

* Set the next release to 0.2.0 ([d080a25](https://github.com/georgeguimaraes/transmuter/commit/d080a254d0b7fbb1c2b468ad6882be5487f42166))


### Documentation

* Add guides and document the public API ([2a8c14d](https://github.com/georgeguimaraes/transmuter/commit/2a8c14dfdcd06a3c5141cea08ac1217fa5b757f0))
* Add the models tested today to the README ([fd31449](https://github.com/georgeguimaraes/transmuter/commit/fd31449311149bcbe117bcfc79dd1d71e9f5f502))
* Document the internal helpers in [@doc](https://github.com/doc) ([c8f1b6d](https://github.com/georgeguimaraes/transmuter/commit/c8f1b6d0b40323da021294c6aa4f929d448ff641))
* Give the drift of a deep graph in native f16 ([f677d59](https://github.com/georgeguimaraes/transmuter/commit/f677d5951a63ef5fa4ad1aba4553257e26926dff))
* Link ONNX to its site in the README ([ffa788e](https://github.com/georgeguimaraes/transmuter/commit/ffa788ea9a3cac0555770f13232db9761d1195d4))
* Read the image preprocessing from preprocessor_config.json ([1b76de4](https://github.com/georgeguimaraes/transmuter/commit/1b76de4d08ec48ee2a03e22d2e39c0ea225bc978))
* Show the text servings first and add a pipelines guide ([3c1740c](https://github.com/georgeguimaraes/transmuter/commit/3c1740c51513dc7274093be277d488d3477a88ac))
* Write the module comments as moduledocs ([ed92a1f](https://github.com/georgeguimaraes/transmuter/commit/ed92a1f59afc4b8e9f5d422bf9a7834aaab01c0f))

## [0.1.1](https://github.com/georgeguimaraes/transmuter/compare/v0.1.0...v0.1.1) (2026-10-19)


### Features

* Add a :cache_size option to compile/3 ([1754311](https://github.com/georgeguimaraes/transmuter/commit/1754311ae6ab38a482a4b9e8b2791307fd4c9337))
* Add a Kokoro text-to-speech example with duration buckets ([25993a5](https://github.com/georgeguimaraes/transmuter/commit/25993a53978a753569b76323ea970c74383da018))
* Add NegativeLogLikelihoodLoss and SoftmaxCrossEntropyLoss ([0e199a0](https://github.com/georgeguimaraes/transmuter/commit/0e199a0a7d1bf7bd630dbecc9794e06a6a214f92))
* Add NonMaxSuppression, Unique and Compress ([ac8fd3d](https://github.com/georgeguimaraes/transmuter/commit/ac8fd3d6089bc612dd50beefe0907be5605c980d))
* Add string operators and ImageDecoder ([fe4bb7e](https://github.com/georgeguimaraes/transmuter/commit/fe4bb7e656ba8bcd1d5d1f0339d070babd45152c))
* Add the QLinearAdd and QLinearMul contrib operators ([d0c18ff](https://github.com/georgeguimaraes/transmuter/commit/d0c18ff7bfd48848e91db47edc8075a99b977c1c))
* Add the random operators ([26309ec](https://github.com/georgeguimaraes/transmuter/commit/26309ecb0486dcbe433413844ce66b955207054c))
* Add Upsample, Scatter, MaxUnpool, BitCast, TensorScatter, CausalConvWithState and LinearAttention ([93748e0](https://github.com/georgeguimaraes/transmuter/commit/93748e0a64b06b3b873263b532feae6a94b2ea73))
* Break the graph at values that are only known at run time ([0a99e9b](https://github.com/georgeguimaraes/transmuter/commit/0a99e9b2015ba9d45985acb15f603479f2aefbbb))
* Evict the least recently used segments after a graph break ([e727dab](https://github.com/georgeguimaraes/transmuter/commit/e727dabc33cdd7f1fc99ccc00faa1a27213012d4))
* Hold strings, sequences and empty optionals in the graph ([d248a79](https://github.com/georgeguimaraes/transmuter/commit/d248a79ab6dd6dad929768215367eeee321e9c33))
* Keep the shape of zero-size values ([39b4a80](https://github.com/georgeguimaraes/transmuter/commit/39b4a80c256256a6a58d6adf5156423d4c6380c8))
* Let a compiled function take inputs of other shapes ([c5930f9](https://github.com/georgeguimaraes/transmuter/commit/c5930f914adf456b88490b5e7c5aac9209ce0e85))
* Pass zero-size values through shape and index operators ([e90688e](https://github.com/georgeguimaraes/transmuter/commit/e90688e3106c6ed7f71ab800c69b33932e57ca40))
* Raise one UnknownValueError for values that are only known at run time ([2710f35](https://github.com/georgeguimaraes/transmuter/commit/2710f352623b22137f9f99898e0fc8eecd0ebb09))
* Support ONNX sequence and optional operators ([5df99f0](https://github.com/georgeguimaraes/transmuter/commit/5df99f0428f8bb97a44fc0c23ffca68eaaaed070))


### Bug Fixes

* Accept a Loop trip count of shape [1] ([f34e686](https://github.com/georgeguimaraes/transmuter/commit/f34e6864227e9a18f8aa3059658a5a53b785a0d4))
* Format the random distribution check the same way on Elixir 1.18 ([e75215f](https://github.com/georgeguimaraes/transmuter/commit/e75215f0cf705c33373f4b2585b6b8620eba3de3))
* Make find_divergence.exs exact for integer outputs and overrides ([e5d074b](https://github.com/georgeguimaraes/transmuter/commit/e5d074b7e010177e2a6a50a171dba5abbe0a77ba))
* Make integer convolutions exact and support Conv auto_pad SAME ([bea89b4](https://github.com/georgeguimaraes/transmuter/commit/bea89b4a1b660eb2c27d1b13ab41a35e829f1a95))
* Match ONNX Runtime for QLinearAdd, QLinearMul and QLinearConv ([4e53ed7](https://github.com/georgeguimaraes/transmuter/commit/4e53ed78904d08220106a1cc61267a35f776a6f0))
* Pass zero-size values through index, elementwise and MatMul operators ([ff0ec30](https://github.com/georgeguimaraes/transmuter/commit/ff0ec305e22b199f57f0b72ed8f2159f63b6ff4e))
* Put literal values in the EMLX compile cache key ([11371fe](https://github.com/georgeguimaraes/transmuter/commit/11371feb8ccbb461367b5682142b61f99b4fa7cf))
* Remove the 4.8 kHz tone from the Kokoro example ([d29be98](https://github.com/georgeguimaraes/transmuter/commit/d29be9880693bc81a5c0c8a0f128e2f15b6a4ff4))
* Run long Loop and Scan nodes as Nx while loops when compiled ([fa4a298](https://github.com/georgeguimaraes/transmuter/commit/fa4a298cd62d1f1555d40ea2722b86222d40b92f))
* Run long recurrences as Nx while loops when compiled ([f1b0501](https://github.com/georgeguimaraes/transmuter/commit/f1b0501d169bd7ea4c73f4380ea5a53ad7b2034f))
* Run the Florence-2 vision encoder and the SmolVLM prefill ([84342cd](https://github.com/georgeguimaraes/transmuter/commit/84342cdaea403813545783c7628aec9bcaabb74b))
* Use output_half_pixel for RoiAlign before opset 16 ([247e8aa](https://github.com/georgeguimaraes/transmuter/commit/247e8aae6c52ef6edb39b84441068978027f3d5d))


### Miscellaneous

* Compare whole integer tensors in the coverage debug tools ([1c51520](https://github.com/georgeguimaraes/transmuter/commit/1c5152046c08940fdc50f88da1efc26e31a0b2ee))
* Format mix.exs ([1f3dbe7](https://github.com/georgeguimaraes/transmuter/commit/1f3dbe7836f0db4de5079c298062a23a1df4c6ec))
* Keep the checkout path out of the op fixture metadata ([8e51aa7](https://github.com/georgeguimaraes/transmuter/commit/8e51aa74674f801328939ad73c475cad0cad6896))
* Name the coverage and fixture scripts by what they do ([5ab0488](https://github.com/georgeguimaraes/transmuter/commit/5ab0488b7c3e2fa5aa1988cb382969f69aa9ee56))
* Remove comments that restate the code ([059702e](https://github.com/georgeguimaraes/transmuter/commit/059702e44bbdaec2ce81f1dc9f33bc9c44275e5f))


### Documentation

* Add a gold coin to the README title ([8c200d0](https://github.com/georgeguimaraes/transmuter/commit/8c200d09cd232fe6fd2218178edff5fa73b8be94))
* Add a Kokoro section to the README ([3f54b81](https://github.com/georgeguimaraes/transmuter/commit/3f54b81cad1ec054b5203760b339557f00acb32f))
* Describe strings, sequences, random values and zero-size tensors ([33af035](https://github.com/georgeguimaraes/transmuter/commit/33af0355d8355a42f6bc14c2ee68ffd55a406c36))
* Explain graph breaks and the two models that do not match value by value ([5f9f61e](https://github.com/georgeguimaraes/transmuter/commit/5f9f61e3c7f9cfff5c6c6ea9bdc8f78988a83c27))
* Explain that Transmuter implements the ONNX operators in Nx ([fb8215c](https://github.com/georgeguimaraes/transmuter/commit/fb8215cde42d509bb590afb0e3a48e482c7d2834))
* Explain the model outputs and the operator tests in the README ([27dd91e](https://github.com/georgeguimaraes/transmuter/commit/27dd91e4eaf94c5b1fcd921d9a6d829fcda221b6))
* Keep 64 compiled decoders in the Kokoro example ([72a6f15](https://github.com/georgeguimaraes/transmuter/commit/72a6f1576d4a9d061be7e4759e4fcbe7ebe8f133))
* Limit the MLX buffer cache and update the Kokoro timings ([00cd10e](https://github.com/georgeguimaraes/transmuter/commit/00cd10e916663c1c6632fcdd6dea819582e7409a))
* List the tested models in the README ([ed4d912](https://github.com/georgeguimaraes/transmuter/commit/ed4d91289f5f064d72f2b2116827667768e7d0f7))
* Say that EMLX runs compiled functions on the GPU on a Mac ([012056e](https://github.com/georgeguimaraes/transmuter/commit/012056ea009920f4ab9b698e4124e98a8967d180))
* Update the Kokoro timings after the performance changes ([278abfd](https://github.com/georgeguimaraes/transmuter/commit/278abfd7546e8e968bc3d23738c3a55667398d1a))
* Use the profile tagline in the README, Hex description and moduledoc ([5e71e50](https://github.com/georgeguimaraes/transmuter/commit/5e71e50f3eee34d0473a263c439c4e132e4fd13e))


### Code Refactoring

* Share one normalize helper across the normalization ops ([d653d3d](https://github.com/georgeguimaraes/transmuter/commit/d653d3d2c42545ecf45fa3ca99792163673b0850))
* Split the operators in ops.ex into modules ([65c5664](https://github.com/georgeguimaraes/transmuter/commit/65c56643609735ac06b2ea2ad04dae41c34943dc))


### Tests

* Add one test for each operator variant ([16e7f96](https://github.com/georgeguimaraes/transmuter/commit/16e7f96e2fa3fd41ce6f297bd810b87b066077a8))


### Performance Improvements

* Frame STFT and pad with slices instead of gathers ([b981f1e](https://github.com/georgeguimaraes/transmuter/commit/b981f1eaad5cf4e7f34b219d499b5b257109d5cd))
* Multiply a matrix with a batch of matrices without a broadcast ([08c3c45](https://github.com/georgeguimaraes/transmuter/commit/08c3c45dde233962bd49047a596ff7da4fad20d2))
* Run a grouped ConvTranspose as one grouped conv ([ef8f50a](https://github.com/georgeguimaraes/transmuter/commit/ef8f50af9d1bacc603e746712271a9c74ce5eff0))
* Share keys and values across grouped query heads without copies ([3ba6f92](https://github.com/georgeguimaraes/transmuter/commit/3ba6f929ce536b12115ce4f2be03a4952d0d0d3e))
