export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
py=~/venvs/mt-r39-dense-r1/bin/python
D=$HOME/.cache/domain-harness/v01110
exec "$D/m154-minicpm5-runtime/build-sm70/bin/llama-server" -m "$D/tm02-dense-acquisition/minicpm5-2b/MiniCPM5-2B-Q4_K_M.gguf" -ngl 0 -t 3 -c 2048 -np 1 --host 127.0.0.1 --port 18477
