# veterinary-assistant-rag

Without Docker:

Run `python -m retrieval.build_faiss_index` to build FAISS for faster embedding lookup.

Download ollama before running `pipeline.py`.

Run `pipeline.py` to download, pre-process data, compare retrieval rankings.

Run `streamlit run app.py` to ask the LLM questions.

With Docker:

`docker compose up -d --build`

`docker compose exec ollama ollama pull qwen2.5:7b`

To check that the LLM has been pulled,
`docker compose exec ollama ollama list`

Go to `localhost:8501` for running app.

## Deploying on GCP (NVIDIA L4 GPU VM)

On the GPU, the query encoder, cross-encoder reranker and Ollama LLM all run
on CUDA, so a query takes a few seconds instead of minutes.

**1. On the VM** (SSH in with `gcloud compute ssh <VM_NAME> --zone <ZONE>`):

```bash
sudo apt-get update && sudo apt-get install -y git
git clone https://github.com/persinammon4/veterinary-assistant-rag.git
cd veterinary-assistant-rag
bash deploy/gcp/setup_vm.sh      # driver, Docker, NVIDIA toolkit, git-lfs
```

If the script installed the NVIDIA driver it asks you to `sudo reboot`. Run
it again after the reboot, then log out and back in so you're in the
`docker` group. Then:

```bash
cd veterinary-assistant-rag
git lfs pull                      # fetch the LFS-tracked corpora
cp deploy/gcp/env.example .env    # model + index settings
alias dc='docker compose -f docker-compose.yml -f docker-compose.gpu.yml'
```

**2. Build the FAISS index for the served DB on the GPU** (about 10 minutes for the 221k-chunk fixed-chunking corpus).
The app checks that the index and DB match, and refuses to start if they don't:

```bash
dc build
dc run --rm --no-deps streamlit python -m retrieval.build_faiss_index --db-path data/veterinary_fixed_chunking.db
```

**3. Start the app.** This pulls `OLLAMA_MODEL` the first time, then loads
the encoders and the LLM onto the GPU:

```bash
dc up -d
dc logs -f streamlit              # wait for "Loaded ... Device: cuda"
nvidia-smi                        # both containers should hold GPU memory
```

**4. Put it on the internet with Cloudflare Tunnel.** The VM opens an
outbound connection to Cloudflare, so no firewall port needs to be opened.

- In the Cloudflare dashboard go to *Zero Trust → Networks → Tunnels →
  Create a tunnel* (type *Cloudflared*). Copy the token and add it to `.env`
  on the VM as `CLOUDFLARE_TUNNEL_TOKEN=...`.
- In the tunnel, add a *Public hostname* (for example `vet.yourdomain.com`)
  with service **HTTP** `streamlit:8501`.
- Recommended: add a *Zero Trust → Access* application on that hostname
  (for example, email one-time PIN for your team), because the app itself
  has no login and every query uses the GPU.

```bash
dc --profile tunnel up -d
dc logs cloudflared               # look for "Registered tunnel connection"
```

For a quick demo without a Cloudflare account or domain, run
`dc --profile quick-tunnel up -d` and copy the
`https://<random>.trycloudflare.com` URL from `dc logs cloudflared-quick`.
That URL changes every time the container restarts.

For admin access without Cloudflare, you can still open an SSH tunnel:
`gcloud compute ssh <VM_NAME> --zone <ZONE> -- -N -L 8501:localhost:8501`

**Start/stop from your laptop:** `deploy/gcp/vetrag` wraps the gcloud
commands. It boots the VM, waits for the app, warms up the LLM and prints
the public URL. Install it once:

```bash
cp deploy/gcp/vetrag ~/.local/bin/vetrag && chmod +x ~/.local/bin/vetrag
```

Then use `vetrag start`, `vetrag stop`, `vetrag status`, `vetrag url` or
`vetrag ssh`. To point it at a different VM, set `VETRAG_INSTANCE`,
`VETRAG_ZONE` and `VETRAG_PROJECT`.

**Updating:** `git pull && dc up -d --build`. **Stopping the VM** when you're
not using it saves the GPU cost. The Docker volumes keep the downloaded models.
