# VoltPoint voice agent

> Customer support prototype from my internship, with fictional data. For my live voice project, see [Allô Paris](https://github.com/karthi108/allo-paris).

A voice AI customer-support agent for an EV-charging network, plus a written assistant for
support staff. **VoltPoint is a fictional company**: all stations, customers, sessions and
knowledge-base articles in this repository are invented demo data.

## What it does

- **Voice agent** (LiveKit Agents): answers drivers on a call. It covers station hours, prices,
  live charger availability, how to start a charge, and payment problems, and it hands over to a
  human (simulated) for danger, vandalism or Care-level issues.
- **Care assistant** (`src/care_assistant_web.py`): a local web page for support agents with
  - a station summary: address, hours, price and live status of each plug;
  - a KB answer: the validated article, what to ask, what to tell the customer, what never to say.

  It uses no language model: every line comes from data, so nothing is invented.

## Design

| Part | How |
|---|---|
| Speech | Deepgram Nova-3 (STT), Deepgram Aura-2 (TTS), BVC noise cancellation, LiveKit turn detector |
| Reasoning | OpenAI chat model, behind a deterministic router (`call_router.py`) that classifies each turn into a call reason first |
| Grounding | Station facts from `backend/`; KB guidance from a validated snapshot (`knowledge/`), with a publish gate and caller-safety checks (no phones, emails or internal tool names) |
| Live status | Read-only OCPI-style CPMS client (`backend/cpms_live.py`): a 2.5 s budget, a rate limiter and a 90 s cache. Any error means "no live status", never a guess |
| Hand-over | `transfer_rules.py` picks the human target. `call_case.py` writes a case summary (JSON) |
| Turn-taking | Fixes from real test calls: short replies, merged cut-off sentences, barge-in on "No. No.", warm imports to remove start-up stalls |

## Run

```bash
uv sync                      # or: pip install -e .[dev]
PYTHONPATH=src pytest -q     # 861 tests, offline
python src/care_assistant_web.py   # http://127.0.0.1:8765
```

The voice agent needs your own keys in the environment: `LIVEKIT_URL`, `LIVEKIT_API_KEY`,
`LIVEKIT_API_SECRET`, `DEEPGRAM_API_KEY` and `OPENAI_API_KEY`. It runs with
`python src/agent.py dev`. Live status is optional (`VOLTPOINT_CPMS_MCP_TOKEN`; the hosts are
placeholders).

## Note

This is a cleaned portfolio version of a prototype I built during an internship, published
with my manager's permission. Employer data, endpoints, internal tool names and the tests
that depended on real data were removed or replaced with fictional equivalents.
