# Kanary Streaming Inference

This repository provides a streaming AED inference example for custom Kanary models,
based on the original NVIDIA NeMo script and extended with per-chunk logging and chunk-level metadata output.

Original source:
- https://github.com/NVIDIA-NeMo/NeMo/blob/main/examples/asr/asr_chunked_inference/aed/speech_to_text_aed_streaming_infer.py

Kanary prompt:
- https://github.com/21jun/kanary_prompt/tree/master

Target script:
- `kanary_speech_to_text_aed_streaming_infer.py`

Main features:
- Chunk-based streaming inference
- Supports `alignatt` and `waitk` decoding policies
- Writes the final transcription as `pred_text`
- Stores chunk-level partial results and timing metadata in `chunk_predictions`

## Requirements

- A Kanary `.nemo` model file, or a pretrained model name
- An input manifest in `jsonl` format
- NeMo and [Kanary prompt]( https://github.com/21jun/kanary_prompt/tree/master) packages installed


## Example

Local `.nemo` file:

```bash
python kanary_speech_to_text_aed_streaming_infer.py \
    model_path="248544.kanary-v2-H200-cont-pretrain5.speech_to_text_aed.EncDecMultiTaskModel.kanary.nemo" \
    dataset_manifest=sample.jsonl \
    output_filename=output.jsonl \
    right_context_secs=0.5 \
    chunk_secs=0.5 \
    left_context_secs=999.0 \
    batch_size=1 \
    clean_groundtruth_text=False \
    langid='ko' \
    decoding.streaming_policy=alignatt
```

From Hugging Face:

```bash
python kanary_speech_to_text_aed_streaming_infer.py \
    pretrained_name="lee1jun/kanary-1b-20260119" \
    dataset_manifest=sample.jsonl \
    output_filename=output.jsonl \
    right_context_secs=0.5 \
    chunk_secs=0.5 \
    left_context_secs=999.0 \
    batch_size=1 \
    clean_groundtruth_text=False \
    langid='ko' \
    decoding.streaming_policy=alignatt
```

The script accepts all of the following model inputs:

- `model_path=/path/to/model.nemo`
- `pretrained_name=owner/model`

## Input Manifest

The following fields are required:

- `audio_filepath`
- `duration`
- `source_lang`
- `target_lang`

Optional fields used when available:

- `itn`
- `foreign`
- `pnc`
- `text`

If `cfg.prompt` is not provided, the script builds a default Kanary prompt from the first manifest record.

## Output

Results are written to `output.jsonl`.

Each record includes at least the following extra fields:

- `pred_text`: final transcription result
- `chunk_predictions`: chunk-level transcription history

Example `chunk_predictions` entry:

```json
{
  "chunk_idx": 4,
  "chunk_text": "I see. Let me check",
  "partial_text": "I see. Let me check",
  "chunk_start_sec": 1.44,
  "chunk_end_sec": 1.92,
  "buffer_start_sec": 0.0,
  "buffer_end_sec": 2.4,
  "new_token_timestamps_sec": [1.92, 1.92]
}
```

Field meanings:

- `chunk_idx`: chunk index starting from 1
- `chunk_text`: newly emitted text from the current chunk
- `partial_text`: accumulated transcription up to the current chunk
- `chunk_start_sec`, `chunk_end_sec`: time range of the current chunk
- `buffer_start_sec`, `buffer_end_sec`: time range of the active audio buffer seen by the decoder
- `new_token_timestamps_sec`: emission timestamps for tokens newly produced in the current chunk


## Logging

During streaming inference, the script prints one log line per chunk.

Example:

```console
[NeMo I ...] [sample=0] [audio=0002.wav] [chunk=5] [chunk_sec=1.920-2.400] [buffer_sec=0.000-2.880] partial='아 매거진 카테고' chunk_text='아 매거진 카테고'
```

Field meanings:

- `sample`: sample index in the current run
- `audio`: input audio filename
- `chunk`: chunk index starting from 1
- `chunk_sec`: time range of the current chunk
- `buffer_sec`: time range of the active audio buffer passed to the encoder
- `partial`: accumulated transcription up to the current chunk
- `chunk_text`: newly emitted text from the current chunk

Notes:

- Empty `chunk_text` is normal. It means the decoder did not emit new text for that chunk.
- With a very large `left_context_secs`, `buffer_start_sec` may stay at `0.0` for short utterances because the full prefix still fits in the buffer.

After each sample or run, the script also prints summary-style logs such as:

```console
[NeMo I ...] i: <final transcription>
[NeMo I ...] Finished writing predictions to output.jsonl!
[NeMo I ...] {'samples': 2, 'tokens': 52, 'wer': 0.0577, ...}
[NeMo I ...] Decoding latency (LAAL): 0.00 ms
```

<details>
<summary>Full log example</summary>

```console
[NeMo I 2026-03-31 19:40:52 nemo_logging:393] Corrected contexts (sec): Left 998.96, Chunk 0.48, Right 0.48
[NeMo I 2026-03-31 19:40:52 nemo_logging:393] Corrected contexts (subsampled encoder frames): Left 12487 - Chunk 6 - Right 6
[NeMo I 2026-03-31 19:40:52 nemo_logging:393] Corrected contexts (in audio samples): Left 15983360 - Chunk 7680 - Right 7680
[NeMo I 2026-03-31 19:40:52 nemo_logging:393] Theoretical latency: 0.96 seconds
  0%|                                                                                                                                                                                                                                                                                                                                                                                                   | 0/11 [00:00<?, ?it/s][NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=1] [chunk_sec=0.000-0.480] [buffer_sec=0.000-0.960] partial='' chunk_text=''
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=2] [chunk_sec=0.480-0.960] [buffer_sec=0.000-1.440] partial='' chunk_text=''
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=3] [chunk_sec=0.960-1.440] [buffer_sec=0.000-1.920] partial='' chunk_text=''
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=4] [chunk_sec=1.440-1.920] [buffer_sec=0.000-2.400] partial='' chunk_text=''
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=5] [chunk_sec=1.920-2.400] [buffer_sec=0.000-2.880] partial='아 매거진 카테고' chunk_text='아 매거진 카테고'
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=6] [chunk_sec=2.400-2.880] [buffer_sec=0.000-3.360] partial='아 매거진 카테고리로 들어가' chunk_text='리로 들어가'
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=7] [chunk_sec=2.880-3.360] [buffer_sec=0.000-3.840] partial='아 매거진 카테고리로 들어가면 되는 거군' chunk_text='면 되는 거군'
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=8] [chunk_sec=3.360-3.840] [buffer_sec=0.000-4.320] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안' chunk_text='요. 술안'
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=9] [chunk_sec=3.840-4.320] [buffer_sec=0.000-4.800] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘' chunk_text='주를 뭘'
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=10] [chunk_sec=4.320-4.800] [buffer_sec=0.000-5.280] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지' chunk_text='먹을지'
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=11] [chunk_sec=4.800-5.280] [buffer_sec=0.000-5.760] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다' chunk_text='고민하다'
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=12] [chunk_sec=5.280-5.760] [buffer_sec=0.000-6.240] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대' chunk_text='가 현대'
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=13] [chunk_sec=5.760-6.240] [buffer_sec=0.000-6.720] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관' chunk_text='식품관'
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=14] [chunk_sec=6.240-6.720] [buffer_sec=0.000-7.200] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구' chunk_text='에서 구'
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=15] [chunk_sec=6.720-7.200] [buffer_sec=0.000-7.680] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구매하려고 했는' chunk_text='매하려고 했는'
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=16] [chunk_sec=7.200-7.680] [buffer_sec=0.000-8.160] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구매하려고 했는데 안주를' chunk_text='데 안주를'
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=17] [chunk_sec=7.680-8.160] [buffer_sec=0.000-8.640] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구매하려고 했는데 안주를 찾' chunk_text='찾'
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=18] [chunk_sec=8.160-8.640] [buffer_sec=0.000-9.120] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구매하려고 했는데 안주를 찾다' chunk_text='다'
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=19] [chunk_sec=8.640-9.120] [buffer_sec=0.000-9.600] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구매하려고 했는데 안주를 찾다 보니까 여' chunk_text='보니까 여'
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=20] [chunk_sec=9.120-9.600] [buffer_sec=0.000-10.080] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구매하려고 했는데 안주를 찾다 보니까 여기 홈' chunk_text='기 홈'
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=21] [chunk_sec=9.600-10.080] [buffer_sec=0.000-10.560] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구매하려고 했는데 안주를 찾다 보니까 여기 홈페' chunk_text='페'
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=22] [chunk_sec=10.080-10.560] [buffer_sec=0.000-11.040] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구매하려고 했는데 안주를 찾다 보니까 여기 홈페이지에서' chunk_text='이지에서'
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=23] [chunk_sec=10.560-11.040] [buffer_sec=0.000-11.520] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구매하려고 했는데 안주를 찾다 보니까 여기 홈페이지에서' chunk_text=''
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=24] [chunk_sec=11.040-11.520] [buffer_sec=0.000-12.000] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구매하려고 했는데 안주를 찾다 보니까 여기 홈페이지에서 어 소' chunk_text='어 소'
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=25] [chunk_sec=11.520-12.000] [buffer_sec=0.000-12.480] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구매하려고 했는데 안주를 찾다 보니까 여기 홈페이지에서 어 소설같은' chunk_text='설같은'
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=26] [chunk_sec=12.000-12.480] [buffer_sec=0.000-12.960] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구매하려고 했는데 안주를 찾다 보니까 여기 홈페이지에서 어 소설같은 현' chunk_text='현'
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=27] [chunk_sec=12.480-12.960] [buffer_sec=0.000-13.440] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구매하려고 했는데 안주를 찾다 보니까 여기 홈페이지에서 어 소설같은 현대 문학' chunk_text='대 문학'
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=28] [chunk_sec=12.960-13.440] [buffer_sec=0.000-13.920] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구매하려고 했는데 안주를 찾다 보니까 여기 홈페이지에서 어 소설같은 현대 문학 식품' chunk_text='식품'
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=29] [chunk_sec=13.440-13.920] [buffer_sec=0.000-14.400] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구매하려고 했는데 안주를 찾다 보니까 여기 홈페이지에서 어 소설같은 현대 문학 식품' chunk_text=''
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=30] [chunk_sec=13.920-14.400] [buffer_sec=0.000-14.880] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구매하려고 했는데 안주를 찾다 보니까 여기 홈페이지에서 어 소설같은 현대 문학 식품을 설명' chunk_text='을 설명'
[NeMo I 2026-03-31 19:40:53 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=31] [chunk_sec=14.400-14.880] [buffer_sec=0.000-15.360] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구매하려고 했는데 안주를 찾다 보니까 여기 홈페이지에서 어 소설같은 현대 문학 식품을 설명하는데 소설' chunk_text='하는데 소설'
[NeMo I 2026-03-31 19:40:54 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=32] [chunk_sec=14.880-15.360] [buffer_sec=0.000-15.840] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구매하려고 했는데 안주를 찾다 보니까 여기 홈페이지에서 어 소설같은 현대 문학 식품을 설명하는데 소설로 이야' chunk_text='로 이야'
[NeMo I 2026-03-31 19:40:54 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=33] [chunk_sec=15.360-15.840] [buffer_sec=0.000-16.320] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구매하려고 했는데 안주를 찾다 보니까 여기 홈페이지에서 어 소설같은 현대 문학 식품을 설명하는데 소설로 이야기를 풀' chunk_text='기를 풀'
[NeMo I 2026-03-31 19:40:54 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=34] [chunk_sec=15.840-16.320] [buffer_sec=0.000-16.800] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구매하려고 했는데 안주를 찾다 보니까 여기 홈페이지에서 어 소설같은 현대 문학 식품을 설명하는데 소설로 이야기를 풀어주면서' chunk_text='어주면서'
[NeMo I 2026-03-31 19:40:54 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=35] [chunk_sec=16.320-16.800] [buffer_sec=0.000-17.280] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구매하려고 했는데 안주를 찾다 보니까 여기 홈페이지에서 어 소설같은 현대 문학 식품을 설명하는데 소설로 이야기를 풀어주면서 어떤 재' chunk_text='어떤 재'
[NeMo I 2026-03-31 19:40:54 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=36] [chunk_sec=16.800-17.280] [buffer_sec=0.000-17.760] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구매하려고 했는데 안주를 찾다 보니까 여기 홈페이지에서 어 소설같은 현대 문학 식품을 설명하는데 소설로 이야기를 풀어주면서 어떤 재료를 어떻' chunk_text='료를 어떻'
[NeMo I 2026-03-31 19:40:54 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=37] [chunk_sec=17.280-17.760] [buffer_sec=0.000-18.240] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구매하려고 했는데 안주를 찾다 보니까 여기 홈페이지에서 어 소설같은 현대 문학 식품을 설명하는데 소설로 이야기를 풀어주면서 어떤 재료를 어떻게 만들' chunk_text='게 만들'
[NeMo I 2026-03-31 19:40:54 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=38] [chunk_sec=17.760-18.240] [buffer_sec=0.000-18.720] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구매하려고 했는데 안주를 찾다 보니까 여기 홈페이지에서 어 소설같은 현대 문학 식품을 설명하는데 소설로 이야기를 풀어주면서 어떤 재료를 어떻게 만들었는' chunk_text='었는'
[NeMo I 2026-03-31 19:40:54 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=39] [chunk_sec=18.240-18.720] [buffer_sec=0.000-19.200] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구매하려고 했는데 안주를 찾다 보니까 여기 홈페이지에서 어 소설같은 현대 문학 식품을 설명하는데 소설로 이야기를 풀어주면서 어떤 재료를 어떻게 만들었는지에 대해 말' chunk_text='지에 대해 말'
[NeMo I 2026-03-31 19:40:54 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=40] [chunk_sec=18.720-19.200] [buffer_sec=0.000-19.680] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구매하려고 했는데 안주를 찾다 보니까 여기 홈페이지에서 어 소설같은 현대 문학 식품을 설명하는데 소설로 이야기를 풀어주면서 어떤 재료를 어떻게 만들었는지에 대해 말해주는데 정' chunk_text='해주는데 정'
[NeMo I 2026-03-31 19:40:54 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=41] [chunk_sec=19.200-19.680] [buffer_sec=0.000-20.160] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구매하려고 했는데 안주를 찾다 보니까 여기 홈페이지에서 어 소설같은 현대 문학 식품을 설명하는데 소설로 이야기를 풀어주면서 어떤 재료를 어떻게 만들었는지에 대해 말해주는데 정말 느' chunk_text='말 느'
[NeMo I 2026-03-31 19:40:54 nemo_logging:393] [sample=0] [audio=0002.wav] [chunk=42] [chunk_sec=19.680-20.160] [buffer_sec=0.000-20.447] partial='아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구매하려고 했는데 안주를 찾다 보니까 여기 홈페이지에서 어 소설같은 현대 문학 식품을 설명하는데 소설로 이야기를 풀어주면서 어떤 재료를 어떻게 만들었는지에 대해 말해주는데 정말 느낌이 새롭더라고요.' chunk_text='낌이 새롭더라고요.'
[NeMo I 2026-03-31 19:40:54 nemo_logging:393] i: 아 매거진 카테고리로 들어가면 되는 거군요. 술안주를 뭘 먹을지 고민하다가 현대 식품관에서 구매하려고 했는데 안주를 찾다 보니까 여기 홈페이지에서 어 소설같은 현대 문학 식품을 설명하는데 소설로 이야기를 풀어주면서 어떤 재료를 어떻게 만들었는지에 대해 말해주는데 정말 느낌이 새롭더라고요.
```

</details>



## Notes

- Actual `chunk_secs` and `right_context_secs` may be corrected to match the encoder frame grid.
- With a very large `left_context_secs`, short utterances may effectively keep all past audio inside the buffer.
- Streaming output may still differ from offline decoding because of incremental decoding and limited right context.
