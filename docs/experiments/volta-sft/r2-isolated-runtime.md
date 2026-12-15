# V100 native SFT E3 — R2 isolated runtime and dependency closure

Issue #3; inherits R1 CPU evidence a8fa5d3c6de23b600158bbc5c86006fe315bec97 / 83ccb0467998db11539851f62dfc96176f344a6b. Frozen PRD and L2 unchanged. No E3 or product acceptance claimed.

## Actual results and experience
- job_01M9WFX74P00NBBRPNKX7HTMWX exit0: V100 occupied by existing PID 39195, 11495/16384MiB used, 30% utilization, 117G disk available. Python 3.13.18 conda base interpreter /home/cc/miniconda3/envs/mt-pruning/bin/python3.13 found through previous read-only venv. Existing projects unchanged.
- job_01M9WFXYZH00HB7FVWNBBHRQHT exit0: actual public PyTorch PEP 658 wheel metadata 30534 bytes SHA256 38064ea64ef7d702099f331317d7218718ea1847e590cef477e3281e977edaea, exact torch 2.10.0+cu126 cp313 candidate, NVIDIA CUDA runtime/cuDNN/cuBLAS and triton dependencies confirmed. No wheel downloaded in this step.
- job_01M9WFYB4T00H532C3M5K1FK3A exit0: jump host uv present, Python 3.12.3, available memory ~2.4GiB, only temporary light resolver work.
- job_01M9WFYYG500C5JVW8WMYBB1NB exit0: uv 0.12.15 resolved 73 packages in 23.72s with target Python 3.13.18, x86_64-manylinux_2_28, --no-build --generate-hashes. Six direct candidate wheel hashes present. Warning: target Python 3.13.18 unavailable on resolver host, 3.12.3 would be used for building dependencies; builds disabled, target platform/version explicitly specified. No target installation inferred. Temp directory removed; file limit set, constrained concurrency. Actual requirements.in:
```
torch @ https://download-r2.pytorch.org/whl/cu126/torch-2.10.0+cu126-cp313-cp313-manylinux_2_28_x86_64.whl#sha256=8568052253534abe27b3ac56d301f69d35ef5ce16479e6a3d7808fb052310919
trl==1.18.0
transformers==5.24.1
peft==0.21.2
accelerate==1.13.0
sacrebleu==2.6.0
```
- Initial capture f57a415f7585312c5eef051bf92ca5652c8455f7 accidentally concatenated stderr into stdout inside lock boundary, 75 apparent entries and 113335 bytes; invalid, never installed. Corrected by extracting ONLY stdout, 73 entries and 113189 ASCII bytes; independently calculated SHA256 equals original source hash 1f029fc63b5d7ecf81acf9d9276ad55aa663492e18b6f78fbf981ffd284b74d3. Verified exact GitHub readback [lock](https://github.com/kaicreator-mm/xModel-Ext/blob/d5e5ab3adadfd877ac38d4c1199144014173c1ba/tests/architecture-volta/requirements.lock), blob 0115ed7399f5e550073d765e926902e1b3d88dc5. Preserve superseded invalid lock history; not an alternate install source. Lesson: separate streams, compare original digest before publication, never rely on file size alone.
- job_01M9WG23HQ00RV0R9CA3G184XX exit255: SSH reverse tunnel connection refused, no remote creation. job_01M9WG2EF800BAQT489GBNZV8E exit0: connection restored, exact base exists, target venv absent; no partial state.
- job_01M9WG2VGD00C5CHH4F2D9NY3K exit0: created /home/cc/venvs/xmodel-ext-v010-volta via actual Python3.13.18 --copies, include-system-site-packages=false, sitepackages isolated, pip26.2.2. Base Python/std library still references existing conda interpreter installation; not a fully independently provisioned Python distribution. No change to other venv or GPU context.
- job_01M9WG3EG900KDBRMXYRJG2YBC exit0: target isolated Python small metadata requests pypi/torch/HF 200 each; prior TLS failure remains historical. Does not prove full wheel/weight download throughput.
- job_01M9WG4EMM00RYV9DMT9WXNPMK atomic temp lock write succeeded; job_01M9WG4XMB00QYJQBXH5PC6C67 exit0: SSH transfer, target lock SHA256 matches above, jump copy removed, disk116G available, memory52.5GiB available, host load4.82/3.44/3.00, GPU still occupied 11499MiB. No credentials/data/model weights transferred.
- Actual install job job_01M9WG5Q0J00D3YV1JJAT58R59 dispatched to target host, not jump. Verified exact lock SHA256 and >30GiB disk floor; CUDA_VISIBLE_DEVICES="" throughout; nice10/ionice idle-priority, pip --no-deps --require-hashes --only-binary=:all: --no-cache-dir --retries 1 --timeout 20 -r exact lock, logs /home/cc/venvs/xmodel-ext-v010-volta/install-r1.log, then pip check and native CPU imports if install succeeds. At checkpoint job RUNNING, downloading 841.9MB torch wheel; no terminal result yet. Do not restart or duplicate until job state reconciled. 600s bound; failure inspect exact logs, preserve no-run or partial environment, do not relabel installation success.

## Disposition
RESOLVER_CLOSURE=PASS_SCOPED (73 package hash-pinned candidate lock, not actual wheel installation);
TARGET_VENV_CREATE=PASS_SCOPED;
LOCK_TARGET_SHA256=PASS;
INSTALL=RUNNING_AT_OBSERVATION;
CUDA_SM70_RUNTIME=NOT_RUN;
NATIVE_TEACHER_SFT_RESUME_EXPORT=NOT_RUN;
E3=BLOCKED_BUSY (last GPU snapshot);
PRODUCT_AC=0/8.
Next actual action: reconcile terminal install receipt and pip check / CPU import evidence; only then actual GPU admission when free, exact wheel/weights/fixtures plus E3. Large model assets not yet downloaded. Keep existing research scope, do not repeat CPU source checks or create a second environment unless specific failure requires it.
