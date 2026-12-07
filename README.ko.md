<p align="center">
  <a href="README.md">English</a> | <a href="README.ko.md">한국어</a>
</p>

<h1 align="center">Maritime GraphRAG</h1>

<p align="center">선박·선사·항만·규제·사고를 다루는 해양 도메인 Neo4j 지식그래프 RAG 시스템 — 멀티홉 검색 벤치마크(벡터 0.70 → 앙상블 0.90)와 실제 해양안전심판 재결서 139건 원인 분석</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Neo4j-Knowledge_Graph-008CC1?logo=neo4j&logoColor=white" alt="Neo4j">
  <img src="https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white" alt="FastAPI">
  <img src="https://img.shields.io/badge/React-Frontend-61DAFB?logo=react&logoColor=black" alt="React">
  <img src="https://img.shields.io/badge/Benchmark-0.70%E2%86%920.90-green.svg" alt="Benchmark">
  <a href="https://github.com/chaeminyoon/Maritime-GraphRAG/actions/workflows/ci.yml"><img src="https://github.com/chaeminyoon/Maritime-GraphRAG/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
</p>

해양 도메인 질의는 본질적으로 관계형입니다. *"부산항에 컨테이너선을 기항시키는 선사는?"*은 `선사 -> 선박 -> 항만` 조인이고, *"울산항 사고 선박에 적용되는 환경 규제는?"*은 `사고 -> 선박 -> 선종 -> 규제` 체인입니다. 순수 벡터 검색은 개별 엔티티 문서는 찾지만 문서 간 조인을 수행하지 못합니다.

이 프로젝트는 두 워크플로우로 구성됩니다. **1부**는 정답 테이블이 확정된 합성 해양 그래프에서 4가지 검색 전략의 멀티홉 성능을 측정하고, **2부**는 가장 성능이 좋았던 병렬 앙상블 + LLM 심판 아키텍처를 **실제 해양안전심판원(해심원) 재결서 139건**에 적용해 FastAPI + React 앱으로 서빙합니다.

---

## 1부: 멀티홉 검색 벤치마크 (합성 해양 세계)

실제 뉴스에는 완전한 정답 관계 테이블이 없으므로 1부에서는 결정론적 합성 코퍼스(선사 `6`, 선박 `14`, 항만 `6`, 규제 `4`, 사고 `6`)를 생성하고, 이를 `42`건의 기사와 단일 문서에는 답이 없는 `20`개 멀티홉 QA 쌍으로 구성했습니다. 무검색(no-retrieval) 대조군을 통해 GPT-4o가 사전 지식으로 답할 수 없음을 먼저 검증했습니다.

### 합성 그래프 스키마

```text
문서 계층    (Article)-[:HAS_CHUNK]->(Content {embedding})
             (Article)-[:PUBLISHED_BY]->(Media)   (Article)-[:BELONGS_TO]->(Category)
             (Article)-[:MENTIONS]->(엔티티)
지식 계층    (Company)-[:OPERATES]->(Vessel {type})
             (Vessel)-[:CALLS_AT]->(Port)
             (Regulation)-[:APPLIES_TO]->(Vessel)
             (Vessel)-[:INVOLVED_IN]->(Incident)-[:OCCURRED_AT]->(Port)
```

정답 엔티티 테이블(`data/corpus/entities.json`)로 추출 노이즈 없이 검색 품질만 분리 측정하며, 실제 비정형 문서에는 `ingest/extract_entities.py`가 동일한 스키마를 LLM으로 추출합니다.

### 검색 전략 비교 (GPT-4o, temp 0)

점수는 생성 답변에 정답 엔티티가 포함됐는지 여부입니다 (`python evaluation/retrieval_benchmark.py`로 재현).

| 검색 방식 | 엔티티 recall | Strict acc | 1홉 (n=11) | 2홉 (n=8) | 3홉 (n=1) |
|---|---:|---:|---:|---:|---:|
| 무검색 (대조군) | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| 벡터 (top-5 청크) | 0.73 | 0.70 | 0.91 | 0.38 | 1.00 |
| 그래프 확장 (VectorCypher) | 0.82 | 0.75 | 0.91 | 0.50 | 1.00 |
| Text2Cypher (그래프 직접 질의) | 0.85 | 0.85 | 1.00 | 0.75 | 0.00 |
| LLM 라우터 (사전 선택) | 0.45 | 0.45 | 0.64 | 0.12 | 1.00 |
| **앙상블 (병렬 실행 + 심판)** | **0.92** | **0.90** | **1.00** | **0.75** | **1.00** |

![Retrieval benchmark](docs/analysis/retrieval_benchmark.png)

**핵심 분석:**

- **벡터 검색은 멀티홉 조인에서 급락합니다**: 1홉(`0.91`)에서 2홉(`0.38`)으로 떨어지며, 조인된 정답이 단일 청크 안에 존재하지 않기 때문입니다.
- **그래프 확장이 일부를 보완합니다 (`2홉 0.50`)**: 언급된 엔티티의 1홉 관계(`X -OPERATES- Y`)를 청크에 덧붙이면 LLM이 컨텍스트 내부에서 일부 조인을 해결합니다.
- **단일 검색기 중에서는 Text2Cypher가 가장 강합니다 (`0.85`)**: DB 단계 조인으로 1홉(`1.00`)·2홉(`0.75`)에 강하지만, 복잡한 3홉 체인에서는 문법적으로 유효하나 결과가 빈 Cypher를 생성했습니다.
- **사전 라우팅은 성능을 악화시킵니다 (`0.45`)**: 결과를 보기 전에 최적 검색기를 예측해야 하므로 20문항 중 11문항에서 오판해 빈 결과("정보 없음")를 반환했습니다.
- **검색 후 선택이 단일 검색기 맹점을 제거합니다 (`0.90`)**: 세 검색기를 병렬 실행한 뒤 LLM 심판이 근거 충실도를 평가해 승자를 고릅니다(Text2Cypher `13회`, 그래프 확장 `6회`, 벡터 `1회` 선택).

**표본 규모 및 지연시간 트레이드오프**: 20문항(`3홉 n=1`) 소규모 벤치마크상 앙상블은 Text2Cypher 대비 정확도 1문항(`18/20` vs `17/20`)을 올리는 대신 평균 응답 시간(`3.7s` vs `1.2~1.9s`)과 LLM·검색 호출 비용이 약 2~3배 증가합니다. 지연시간이 중요한 운영 환경에서는 1차 Text2Cypher가 빈 결과나 저신뢰를 반환할 때만 병렬 앙상블로 fallback하는 신뢰도 게이트 방식이 효과적인 최적화 경로입니다.

*구현 노트*: Text2Cypher 답변을 근거화하려면 값만 반환하지 않고 주체(`RETURN v.name, v.type`)를 함께 반환해야 하며, Neo4j 자동 추출 스키마 대신 `app.py`의 큐레이션 스키마 프롬프트가 안정적인 Cypher 생성을 보장했습니다.

---

## 2부: 실데이터 인과 그래프 및 웹 앱 (해심원 재결서 139건)

2부는 검증된 병렬 앙상블 아키텍처를 **중앙해양안전심판원 실제 재결서 139건(2025–2026, 공공누리)**에 적용합니다. 재결서(`PDF`/`HWP`/`HWPX`)를 파싱해 고정 원인 분류 체계로 정규화한 뒤 Neo4j 그래프로 구축했습니다.

```text
(Accident {type, night, weather})-[:INVOLVES]->(AVessel {type, tonnage})
(Accident)-[:HAS_CAUSE]->(Cause)-[:OF_TYPE]->(CauseCategory)
(Cause)-[:LEADS_TO]->(Cause)          # 판시된 원인 사슬
(Accident)-[:IMPOSED]->(Sanction)     (Accident)-[:CITES]->(Law)
```

### 크로스 문서 원인 분석

개별 재결서는 단일 사고만 서술하지만, 그래프를 횡단 질의하면 전체 코퍼스의 구조적 패턴이 드러납니다.

| 크로스 문서 질문 | 그래프 분석 결과 (139건) |
|---|---|
| 가장 빈번한 원인 사슬 | **"작업안전수칙 미준수 -> 안전관리체제 미흡" (22건)**: 개인 과실이 조직 관리 실패로 이어지는 패턴이 반복 판시됨 |
| 충돌 사고 주원인 | **경계 소홀** (충돌 35건 중 44회 판시): 주간·야간 빈도는 동일(`24` vs `24`)하며, 조선 부적절과 기상 요인은 야간에 집중 |
| 어선 vs 상선 비교 | 어선 사고가 경계 소홀(`38` vs `14`)과 정비·점검 소홀(`13` vs `2`)에서 높은 비중을 차지 |
| 가장 무거운 처분 요인 | **적재·고박 불량**: 평균 업무정지 `6.6개월` (경계 소홀은 `1.8개월`) |

![Accident insights](docs/analysis/accident_insights.png)

추출된 구조화 그래프 데이터(`data/kmst/accidents_graph.json`)가 저장소에 커밋되어 있어 재수집이나 OpenAI 키 없이도 그래프 구축과 분석 재현이 가능합니다.

### 인터랙티브 Q&A 웹 애플리케이션

FastAPI + React 앱은 **실제 139건 해심원 사고 그래프** 위에서 동작합니다. 질의마다 벡터 검색·그래프 확장·Text2Cypher를 병렬 실행하고 LLM 심판이 근거가 가장 탄탄한 컨텍스트를 선택한 뒤, 근거 청크·사고·원인·선박을 `d3-force` 서브그래프로 시각화합니다.

![Best-of 검색기 앙상블](docs/images/ensemble-architecture.svg)

![Aggregate query with evidence graph](docs/images/result_screen.png)

| 검색 화면 | 개별 사고 질의 (청크 -> 사고 -> 원인) |
|---|---|
| ![Search screen](docs/images/search_screen.png) | ![Accident result](docs/images/result_accident.png) |

---

## 빠른 시작

먼저 Neo4j와 파이썬 환경을 준비합니다.

```bash
docker run -d --name maritime-neo4j -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/maritime123 neo4j:5

pip install -r requirements.txt
cp .env.example .env   # OPENAI_API_KEY, NEO4J_PASSWORD 설정
```

### 트랙 A: 웹 앱 실행 (2부 실제 해심원 사고 그래프)

```bash
python graph/build_accident_graph.py       # 커밋된 data/kmst/accidents_graph.json 적재
uvicorn app:app --port 8001                # FastAPI 백엔드
cd frontend && npm install && npm run dev  # React UI (http://localhost:5173)
```

*(선택: 원문에서 재추출하려면 `ingest/fetch_kmst_verdicts.py` 또는 `ingest/parse_manual_verdicts.py` -> `ingest/extract_accidents.py` 실행 후 `python evaluation/accident_insights.py` 실행)*

### 트랙 B: 검색 벤치마크 재현 (1부 합성 코퍼스)

```bash
python ingest/generate_corpus.py
python graph/build_graph.py
python evaluation/retrieval_benchmark.py
```

### 오프라인 단위 테스트

```bash
pytest -q tests/
```

## 저장소 구조

| 경로 | 내용 |
|---|---|
| `ingest/generate_corpus.py` | 결정론적 합성 해양 코퍼스, 엔티티 테이블, QA 벤치마크 |
| `ingest/extract_entities.py` | 실제 문서용 LLM 엔티티·관계 추출기 (1부 스키마 호환) |
| `ingest/fetch_kmst_verdicts.py`, `parse_manual_verdicts.py`, `extract_accidents.py` | 해심원 재결서 수집, 파싱, 원인 사슬 추출 |
| `graph/build_graph.py`, `graph/build_accident_graph.py` | Neo4j 그래프 빌더 (1부 합성 세계 / 2부 해심원 사고) |
| `evaluation/retrieval_benchmark.py`, `accident_insights.py` | 멀티홉 검색 벤치마크 및 크로스 문서 원인 분석 |
| `app.py`, `frontend/` | FastAPI 병렬 앙상블 백엔드 & React `d3-force` 검색 UI |
| `tests/`, `docs/` | 오프라인 단위 테스트(CI 검증) 및 아키텍처·분석 자료 |
| `data/` | 커밋된 합성 코퍼스(`corpus/`) 및 해심원 사고 그래프(`kmst/`) |

## 한계와 주의사항

- **벤치마크 표본 규모**: 1부는 템플릿 문체 기사 `42`건·QA `20`문항(`3홉 n=1`, temperature `0`)으로 구성되어, 실제 뉴스의 패러프레이즈가 더해지면 전 전략 점수가 하락할 수 있습니다.
- **비검증 LLM 원인 라벨**: 2부 원인 분류는 최근 `139`건(`2025–2026`)에 대해 `gpt-4o`로 추출한 결과이며 사람 검수나 종단 표본이 아니므로 그래프 분석 시연 용도로 해석해야 합니다.
- **1부 정답 지식 계층**: 1부는 검색 성능 자체를 분리 측정하기 위해 정답 엔티티 테이블을 적재했으며, 비정형 원문에서 `extract_entities.py`를 쓸 경우 추출 오류가 추가됩니다.

## 관련 프로젝트 및 라이선스

- [Parse-Everything](https://github.com/chaeminyoon/Parse-Everything): RAG 코퍼스 전단계 자기치유 문서 파싱
- [Vehicle-Anomaly-Algorithm](https://github.com/chaeminyoon/Vehicle-Anomaly-Algorithm) · [AIS-Traffic-Model](https://github.com/chaeminyoon/AIS-Traffic-Model) · [CBM-Anomaly-Dashboard](https://github.com/chaeminyoon/CBM-Anomaly-Dashboard)
- 라이선스: [MIT](LICENSE)
