# Third-party sources and licenses

This repository does not redistribute third-party corpora, model weights, or
official baseline repositories. The following sources are referenced or used by
the research code; consult each project for its current license.

## Datasets

- Cranfield IR test collection — original distributor.
- MS MARCO — Microsoft Research; see the MS MARCO terms.
- Natural Questions — Google; see the NQ terms.
- HotpotQA — HotpotQA authors; see the project license.
- MuSiQue — MuSiQue authors; see the project license.
- TriviaQA — TriviaQA authors; see the project license.

## Attack / defense code referenced in the manuscript

- PoisonedRAG: <https://github.com/sleeepeer/PoisonedRAG>
- RevPRAG: <https://github.com/simpleaday/RevPRAG>
- RAGForensics / RAG Responsibility Attribution:
  <https://github.com/zhangbl6618/RAG-Responsibility-Attribution>
- TrustRAG: <https://github.com/HuichiZhou/TrustRAG>

The revision includes reimplementations/adapters for some baselines, not copies
of these repositories. If you reuse third-party code, follow its license.

## Models

- Qwen API-served models (DashScope-compatible endpoint) for poison generation
  and LLM judging.
- Llama-3.2-3B for the local LoRA poison generator; the base weights and adapter
  are not included.

## Chaincode

The `evidenceaudit_msmarco` chaincode is included as research code under the
repository's MIT license. Hyperledger Fabric itself is Apache-2.0; see the
Fabric project for details.
