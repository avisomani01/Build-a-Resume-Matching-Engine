# Resume Matching Engine 🎯
### Redrob AI Campus Hackathon — McKinley Rice

A resume matching engine built in pure Python that ranks candidates 
against job descriptions using TF-IDF vectors and cosine similarity.

## Problem
Given 10 resumes with noisy/misspelled skills and 3 job descriptions 
from Korean tech companies (Kakao, Naver, Line), identify the top 3 
matching candidates per role.

## Approach
1. **Skill Normalization** — Split on commas, lowercase, apply alias 
   mapping (multi-word phrases first), discard unknown tokens
2. **Deduplication** — Each canonical skill appears once per resume
3. **Vocabulary Construction** — Shared vocab from all resume skills, 
   sorted alphabetically
4. **TF-IDF Vectors** — TF = 1/N, IDF = ln(10/df), no smoothing
5. **JD Binary Vectors** — 1 if skill in vocab, 0 otherwise
6. **Cosine Similarity** — dot(A,B) / (|A| × |B|), top 3 per JD

## Results
| JD | Company | Role | Top 3 Candidates |
|----|---------|------|-----------------|
| JD-1 | Kakao | ML Engineer | Sneha Patel(0.57), Karan Mehta(0.53), Arjun Sharma(0.40) |
| JD-2 | Naver | Backend Engineer | Rahul Gupta(0.81), Ananya Krishnan(0.28), Deepika Rao(0.19) |
| JD-3 | Line | Frontend Engineer | Aditya Kumar(0.67), Priya Nair(0.58), Ananya Krishnan(0.35) |

## Tech Stack
- Python 3.x
- Standard library only (`math`)
- No numpy, pandas, or scikit-learn

## How to Run
```bash
python resume_matcher_final.py
```

## Key Design Decisions
- Multi-word alias phrases matched before single tokens (longest key first)
- `pytorch` and `redis` appear in JDs but not in any resume vocabulary,
  so they correctly contribute 0 to JD binary vectors
- Ties broken alphabetically by candidate name

## Files
- `resume_matcher_final.py` — Main engine with full diagnostics
