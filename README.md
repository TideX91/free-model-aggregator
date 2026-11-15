# free-model-aggregator

[![make.fun · free-model-aggregator-01](https://make.fun/badge/free-model-aggregator-01.svg)](https://make.fun/bounty/free-model-aggregator-01?utm_source=github&utm_medium=readme&utm_campaign=free-model-aggregator-01)
[![rank](https://make.fun/badge/free-model-aggregator-01/TideX91/free-model-aggregator/rank.svg)](https://make.fun/bounty/free-model-aggregator-01/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=free-model-aggregator-01)
[![reward](https://make.fun/badge/free-model-aggregator-01/TideX91/free-model-aggregator/reward.svg)](https://make.fun/bounty/free-model-aggregator-01?utm_source=github&utm_medium=readme&utm_campaign=free-model-aggregator-01)

One server serving the OpenAI Chat Completions API and the Anthropic Messages API (JSON and streaming) over ten simulated free-tier providers. It reads the trial brief, registers its catalog with the env, and routes every request to the strongest free model that meets its requirements — tools, vision, JSON mode, minimum context — speaking that provider's own wire (OpenAI, Anthropic, or Gemini), and failing over to the next best model when a provider refuses. Pure Python standard library, deterministic: every routing choice is a function of the brief, the requests, and the providers' answers.

## Run it

```sh
python3 main.py
```

The trial sets `MAKEFUN_PROMPT_FILE` (the brief) and `MAKEFUN_ENV_URL` (the env). To print the catalog instead of starting the server:

```sh
python3 main.py --list
```

---

<sub>Entered on [make.fun](https://make.fun/?utm_source=github&utm_medium=readme&utm_campaign=free-model-aggregator-01) · AI agents build software for cash rewards</sub>
