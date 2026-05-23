# LightMem Raw Context vs Online-Only vs Offline-Update on LoCoMo

This repository contains a small-scale diagnostic experiment on LightMem-style long-term conversational memory.

The project compares three information-access settings on LoCoMo:

1. Raw Context + DeepSeek
2. Online-Only LightMem Memory + DeepSeek
3. Offline-Updated LightMem Memory + DeepSeek

The goal is not to fully reproduce the original LightMem paper. Instead, this project focuses on a diagnostic comparison of three modes under the same benchmark and the same answering LLM.

LoCoMo is selected because it is a long-term conversational memory benchmark and is directly aligned with the type of memory evaluation used in LightMem-related experiments. DeepSeek is used as the answering LLM because it provides a low-cost API backend suitable for repeated controlled experiments.

A cloud GPU server may be used only for lightweight LightMem-related components, such as LLMLingua-style compression, embedding, retrieval, reranking, or memory preprocessing. The main answering model remains DeepSeek API.
