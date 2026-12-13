# Problem Statement

## AI-Powered Restaurant Recommendation System (Zomato Use Case)

Build an AI-powered restaurant recommendation service inspired by Zomato. The system should suggest restaurants that match a user's preferences by combining structured restaurant data with a Large Language Model (LLM).

## Objective

Design and implement an application that:

- Takes user preferences (location, budget, cuisine, and ratings)
- Uses a real-world dataset of restaurants
- Uses an LLM to generate personalized, human-like recommendations
- Displays clear and useful results to the user

## System Workflow

### 1. Data Ingestion

- Load and preprocess the Zomato dataset from Hugging Face: [ManikaSaini/zomato-restaurant-recommendation](https://huggingface.co/datasets/ManikaSaini/zomato-restaurant-recommendation)
- Extract the relevant fields, such as restaurant name, location, cuisine, cost and rating.

### 2. User Input

Collect these user preferences:

| Preference | Examples |
|---|---|
| Location | Delhi, Bangalore |
| Budget | Low, Medium, High |
| Cuisine | Italian, Chinese |
| Minimum rating | — |
| Additional preferences | Family-friendly, quick service |

### 3. Integration Layer

- Filter and prepare the restaurant data that matches the user input
- Pass the structured results into an LLM prompt
- Design a prompt that helps the LLM reason about and rank the options

### 4. Recommendation Engine

Use the LLM to:

- Rank restaurants
- Explain why each recommendation fits
- Optionally summarize the choices

### 5. Output Display

Present the top recommendations in a user-friendly format, showing for each:

- Restaurant name
- Cuisine
- Rating
- Estimated cost
- AI-generated explanation

## Workflow Summary

```
User preferences ──► Filter dataset (location, budget, cuisine, rating)
                          │
                          ▼
              Structured candidate list ──► LLM prompt
                                               │
                                               ▼
                        Ranked recommendations + explanations
                                               │
                                               ▼
                                     User-friendly display
```
