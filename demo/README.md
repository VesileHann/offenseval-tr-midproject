# Live forum

Run from the repository root. On the prepared machine, start Ollama if necessary and run

```sh
.venv/bin/python demo/app.py
```

Open [the forum](http://127.0.0.1:8000). Start a few minutes before presenting so the two examples finish. Click Guest to enter a display name. Post a Turkish comment and expand the prediction row to see timings and BERTurk's score. Try **Test results** to show the paper's comparison.

A comment shows **Pending review** as soon as any model returns OFF. It stays visible for discussion, even if other models disagree. This is a demonstration status with no review queue or automatic removal.

For audience participation, use `--lan` and share `http://<your-LAN-IP>:8000` with people on the same trusted network. Some campus networks isolate devices. This temporary server has no authentication or moderation. All participants see submitted text immediately, including offensive content. Use nicknames and avoid sensitive data. The last 100 posts live in memory. Stop with Ctrl+C and restart to reset.

## Switching models during the talk

Open the loopback address on the presentation computer. Under **Active models**, choose **Gemma 2 9B** or **Qwen3 8B**. Only the local presenter can switch. The forum finishes pending work before allowing a switch, unloads the other demo LLM, then warms the selected one. Allow a couple of minutes on a cold disk. TF-IDF and BERTurk continue on CPU while the LLM loads.

The newly selected LLM also classifies the most recent comment if its prediction is missing. Older comments keep their original results. The switch applies to everyone in the room. Use the default mode on a 6 GB GPU. The optional `--llm both` mode runs sequentially and can be slow.

## Setup on another machine

1. Install the project with `uv sync --extra finetune`. The first launch downloads the official data ZIP if absent. The server also needs the tracked results files.
2. Copy the entire `runs/demo-berturk/` folder from the prepared computer. It is excluded from Git. Alternatively, on a CUDA machine run `.venv/bin/python demo/train.py` once to recreate the checkpoint using the project's 400-update training loop. Training replaces the demo checkpoint. Inference runs on CPU.
3. Start Ollama and run `ollama pull gemma2:9b` and `ollama pull qwen3:8b` once. Allow approximately 11 GB of disk space. The server checks the local Ollama API on port 11434 at startup. Restart the forum after adding models.
4. Run the command above. The default uses Qwen when available, otherwise Gemma. The switch appears when both models are installed. Use `--llm both` for all four classifiers. On GPUs that fit one LLM, switching models can take over a minute per comment. Use `--llm qwen` or `--llm gemma` to keep one model resident on limited hardware. Use `--llm none` for only TF-IDF and BERTurk. Change the port with `--port 8001`.

## What to say during the demo

- TF-IDF and the freshly fine-tuned BERTurk use the project's run 1 subset of 750 tweets (seed 43). BERTurk truncates at 128 tokens. The forum uses a 0.5 cutoff. The paper used five-fold threshold selection.
- Gemma 2 9B and Qwen3 8B see the same eight examples from run 1. Local Ollama models generate a constrained A or B answer. The paper calibrated log-odds thresholds on 742 other labels. Live predictions illustrate the task and can differ from those experiments.
- The test results view reads the frozen summaries. Audience comments do not train the models or change the test results.
- Start with “Vapurda çay içmeyi seviyorum.” Then try “Sen tam bir aptalsın.” Ask which words may explain any disagreement.

Run the forum tests with `.venv/bin/python -m pytest demo/test_forum.py`.
