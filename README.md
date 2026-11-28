# Intent Qualification System

A local AI system that turns natural-language company-search queries into structured requirements and returns a ranked list of candidate companies.

The pipeline combines structured query extraction, feature-specific embedding comparisons, weighted softmin aggregation, numerical filtering, and an IVF index built with K-Means.

## Objective

The scope of this project is to retrieve companies that satisfy the user's intent, including:
- Business activity and offerings
- Customer segments and business models
- Geographic requirements
- Founding year, revenue, and employee-count constraints
- Additional information regarding website url, country code, etc.

## Architecture

### Structured Query Extraction
Local AI model (LFM 3 1.7B in Q4) served through llama.cpp processes the input query and provides structured output via Pydantic with separation of company requirements via its feature classes: 
  - Identity — listing status, website URL
  - Industry — industry type
  - Description — company description
  - Core offerings — products and services
  - Business model — business models
  - Target markets — customer segments and industries served
  - Geography — country or region, town or city
  - Structured — founding year, employee count, annual revenue
  

### Company Database Representation
The JSONL database is embedded using the Nemotron 3.5  1B ( in bf16) embedding model for each company class, resulting in a normalized embedding vector of size 8 x 512. 
For scalability purposes and reduced semantic search latency, the vector embeddings were grouped with K means algorithm, for each feature class, with automatic selection of the adequate number of centroids through the maximum distance from the line given by the maximum and minimum values ( Elbow Method). After this each cluster is stored as an inverted list containing the indices of its assigned embedding vectors.

### Candidate Retrieval, Ranking and Filtering
- The candidates were retrived by first checking the closest n clusters ( minimum L2 distance) and extracting the representations of each selected cluster, then the dot product between the query embedding and each company embbeding was done for each feature class, dropping missing data from the search ( set with 0 similarity). 
- This was followed by weighted softmin aggregation with predefined weights to reduce the risk of strong matches on some features masking weak matches on others. I selected the weigths as "identity" = 5%, "industry" = 15%, "description" = 10%, "core_offerings" = 25%, "business_model" = 15%, "target_markets" = 20%, "geography" = 5%, "structured" = 5%. 
- At the end, numerical filtering was applied for the founding year, revenue  and employee count  ( greater, under, equal), followed by the selection of the top 10 candidates.

## Implementation Decisions

- **Corresponding feature groups:** Query requirements are compared with matching company fields to reduce interference between unrelated attributes.
- **Weighted softmin:** Aggregation emphasizes weak feature matches, limiting their compensation by strong matches elsewhere. Weights are manually selected and normalized over active query groups.
- **Numerical filtering:** Explicit comparisons enforce founding-year, revenue and employee-count constraints independently of semantic similarity.
- **IVF retrieval:** Only selected clusters are explored to reduce vector comparisons. This may omit relevant candidates and introduces a recall–latency trade-off.
- **Missing fields:** Empty company groups receive a score of zero, representing missing evidence rather than a confirmed contradiction. Missing numerical values are excluded when the corresponding constraint is required.

## Installation
Install the Python dependencies and a compatible PyTorch build. Download the LFM3-1.7B Q4 GGUF model and configure its path (also replace in my code) and the llama.cpp executable. Nemotron embeddings are loaded through Sentence Transformers.

## Usage
Configure the dataset, model paths, encoder device, `tau` and `nprobe`, then run:

```bash
python Intent_Qualification_base.py
```

The script starts llama-server and builds or loads the cached embeddings and IVF index. Evaluation results, structured extractions and latencies are appended to `search_results.jsonl`.

## Evaluation
- Twelve evaluation queries executed sequentially across repeated runs.
- Separate latency measurements for structured extraction and semantic search.
- Structured outputs, hyperparameters and Top-10 results saved in JSONL format.
- Mean, median and P95 latency reported for each processing stage.
- IVF retrieval fidelity assessed against exhaustive search when that comparison is performed.

## Results

Sequential execution latency, in seconds:

| Stage | Mean | Median | P95 |
|---|---:|---:|---:|
| SLM extraction | 28.59 | 27.90 | 33.93 |
| Semantic search | 1.66 | 1.64 | 2.83 |

## Limitations
- Structured extraction may omit or misinterpret requirements.
- Missing, inconsistent or duplicate company records can affect results.
- IVF may omit candidates located in unexplored clusters.
- Semantic similarity does not guarantee that every requirement is satisfied.
- Feature weights are manually selected.
- Large-scale performance and semantic relevance require further evaluation.

## Future Improvements

- Evaluate a faster query-extraction model or a limited reasoning budget while preserving extraction completeness.
- Compare IVF against exhaustive search to measure retrieval fidelity and latency across different `nprobe` values.
- Benchmark larger datasets to assess index construction time, memory usage and query throughput.
- Explore hybrid retrieval combining semantic similarity with BM25.
- Calibrate feature weights using an independently labelled evaluation set.
- Improve handling of geographic constraints, duplicate records and conflicting company attributes.
- Distinguish verified matches from uncertain candidates and allow queries to return no qualified results.

## Reproducibility
Evaluation records include the original query, structured extraction, `tau`, `nprobe`, concurrency, component latencies and Top-10 results.

Cached embeddings and IVF indices can be reused. Rebuilding the index may produce different clusters unless random seeds and model versions are fixed.

## Repository Structure
- `Intent_Qualification_base.py`: query extraction, embedding generation, index construction, retrieval and evaluation.
- `search_results.jsonl`: saved evaluation outputs and latency measurements.
