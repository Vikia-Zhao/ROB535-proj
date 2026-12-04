#!/usr/bin/env bash
# Stop the Code-as-World vLLM server (bracket pattern avoids matching this shell itself).
pkill -f "[v]llm serve weights/4b"; sleep 10; pkill -9 -f "[V]LLM::EngineCore"; echo "vLLM stopped"
