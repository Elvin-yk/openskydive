# Public OpenSkydive v4 1080p policy

The [public Omni v4 adapter](https://huggingface.co/rui232/openskydive-omni-3b-v4-1080-lora)
predicts the next desktop action from a screenshot. It was trained on the
Qwen2.5-Omni-3B Thinker with [compact-v2](https://huggingface.co/rui232/openskydive-omni-3b-compact-v2-lora)
already merged. The preset below exports that public supervised checkpoint.
The later RFT checkpoint described in [the training report](V4_1080P_RL.md)
has separate weights.

## Export once

Run from the repository root with a supported CUDA build of PyTorch and
matching torchvision. Allow space for the Hub cache, a 9.4 GB fp16 export
and enough host memory for merging. Set `HF_HOME` to the desired cache
directory before starting Python.

```bash
python -m pip install -e ".[local-omni]"
python training/export_merged_l2.py --preset v4-1080 --output ./training/outputs/v4-1080
```

Pass `--model /path/to/Qwen2.5-Omni-3B` to reuse an unmodified local base.
The preset pins both adapters by Hub revision, checks their safetensors
against the target modules and records the sources in `export_meta.json`.
Keep this file beside the weights. Do not merge either adapter a second time.

## Start the gateway

```bash
python -m openskydive gateway --provider local-omni --model ./training/outputs/v4-1080 --preload --no-stt
```

Connect the desktop client to `127.0.0.1:8780`. To check connectivity in
an isolated workspace first, run the following in a second terminal.

```bash
python -m openskydive serve --virtual --vision-only --gateway-url 127.0.0.1:8780 --realtime --max-steps 10
```

The gateway recognizes the preset, skips the legacy JSON adapter and
uses compact commands with one current frame plus text history. By default
it reuses the system prefix KV cache and loads the merged weights in NF4.
`--no-4bit` requests the unquantized path. `--image-max-pixels` can lower the
2,359,296 pixel budget for large targets. Check fine text and small icons
before adopting a lower budget. Long tasks still need supervision.

## Optional click refinement

The [Holo 4B LoRA](https://huggingface.co/rui232/openskydive-holo-3.1-4b-lora-1080)
locates a named element. The client runs it separately from the policy.
Install the same dependencies on the client, and download the unquantized
[Holo-3.1-4B](https://huggingface.co/Hcompany/Holo-3.1-4B) base and adapter
to separate folders.

```bash
hf download Hcompany/Holo-3.1-4B --local-dir ./training/cache/holo4
hf download rui232/openskydive-holo-3.1-4b-lora-1080 --revision 89150ddf49293226e744eec06d86a4cafef5dc4b --include adapter_config.json adapter_model.safetensors --local-dir ./training/cache/holo4-v4
```

Set `OPENSKYDIVE_HOLO_ADAPTER` to the absolute path of the adapter directory
in the **client** environment. Set `grounder_base_url` to `local://holo`,
`grounder_model` to the absolute path of the base directory and
`grounder_zoom_crop` to `false` to search the entire screen when the
policy's initial coordinates can be far off. The default timeout with this
adapter is 90 seconds including the first load. Override it with
`OPENSKYDIVE_HOLO_TIMEOUT_S`. If refinement times out, the existing client
can retain the original point. Review clicks during evaluation.

Holo requires CUDA bfloat16. A single consumer GPU may lack enough free
memory for both models at once. In that case run the policy gateway on
another GPU or leave refinement disabled. The gateway alone does not
enable Holo, launch programs or perform browser navigation.
