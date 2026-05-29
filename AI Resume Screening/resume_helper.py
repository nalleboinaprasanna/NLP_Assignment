"""
resume_helper.py  — Helper functions for AI Resume Screening
=============================================================
This file contains all the "behind the scenes" logic:
  1. Connecting to the Groq LLM
  2. Prompt templates (what we ask the AI to do)
  3. Four pipeline steps: extract → match → score → explain

The original project split this across 8 files (4 prompts + 4 chains).
Here we keep everything in ONE file so it's easier to read and debug.
"""

import os
import json

# ─── Load API key from .env file ─────────────────────────────────────────────
# dotenv reads the .env file and sets environment variables so we don't
# have to hardcode secret keys in our code (that would be a security risk!)
from dotenv import load_dotenv
load_dotenv()

# groq is the Python SDK for the Groq API (very fast LLM inference)
from groq import Groq

# Create a Groq client using our API key
client = Groq(api_key=os.getenv("GROQ_API_KEY"))


# =============================================================================
# PROMPT TEMPLATES
# =============================================================================
# These are the instructions we send to the AI model.
# We use {placeholders} that get filled in later with actual data.
# The double braces {{ }} are escaped braces so Python doesn't treat them
# as format placeholders.

EXTRACT_PROMPT = """
You are helping a student project. Read the resume below and extract
key information from it.

Resume:
{resume}

Return your answer ONLY as JSON in this exact format (no extra text):
{{
  "skills": ["skill1", "skill2"],
  "experience": "X years as ...",
  "tools": ["tool1", "tool2"]
}}
"""

MATCH_PROMPT = """
You are an AI assistant for a student project.

Compare the candidate's extracted info with the job description.
Tell us which skills match and which are missing.

Candidate Info:
{skills}

Job Description:
{job}

Return ONLY JSON in this format:
{{
  "matching_skills": [],
  "missing_skills": [],
  "match_percentage": 0
}}
"""

EXPLAIN_PROMPT = """
You are a helpful career advisor for a student project.

A candidate was evaluated for a job. Here are the results:

Score: {score}%
Match Details: {match_result}

Write a short, friendly explanation (3-4 sentences) about:
- What the candidate did well
- What skills they are missing
- A suggestion for improvement

Keep it simple and encouraging. Do NOT return JSON.
"""


# =============================================================================
# LLM CALL FUNCTION
# =============================================================================
# This is the core function — it sends a prompt to the Groq API and
# gets back the AI's response as a string.

def ask_llm(prompt_text):
    """
    Sends a prompt to Groq's LLaMA model and returns the response text.

    We use temperature=0 so the model gives consistent (non-random) answers.
    The system message tells the AI to only return clean JSON when needed.
    """
    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",   # fast + free-tier friendly
        messages=[
            {
                "role": "system",
                "content": "You are a helpful AI. Return clean output only."
            },
            {
                "role": "user",
                "content": prompt_text
            }
        ],
        temperature=0   # 0 = deterministic, same input → same output
    )

    # The API returns a complex object; we just need the text content
    return response.choices[0].message.content


# =============================================================================
# PIPELINE STEP 1 — EXTRACT SKILLS FROM RESUME
# =============================================================================

def step_extract(resume_text):
    """
    Takes raw resume text and asks the AI to pull out skills,
    experience, and tools in a structured JSON format.
    """
    filled_prompt = EXTRACT_PROMPT.format(resume=resume_text)
    result = ask_llm(filled_prompt)
    return result


# =============================================================================
# PIPELINE STEP 2 — MATCH SKILLS WITH JOB DESCRIPTION
# =============================================================================

def step_match(extracted_info, job_desc):
    """
    Compares the extracted skills with what the job needs.
    Returns matching skills, missing skills, and a percentage.
    """
    filled_prompt = MATCH_PROMPT.format(skills=extracted_info, job=job_desc)
    result = ask_llm(filled_prompt)
    return result


# =============================================================================
# PIPELINE STEP 3 — CALCULATE SCORE
# =============================================================================

def step_score(match_result_text):
    """
    Reads the match JSON and pulls out the match_percentage as the score.

    This step does NOT need the AI — it's simple JSON parsing.
    In the original project, this was also done without an LLM call.
    """
    try:
        # Try to parse the JSON string into a Python dictionary
        data = json.loads(match_result_text)
        score = data.get("match_percentage", 0)
    except json.JSONDecodeError:
        # If the AI returned something weird, default to 0
        score = 0

    return score


# =============================================================================
# PIPELINE STEP 4 — EXPLAIN THE RESULT
# =============================================================================

def step_explain(score_value, match_result_text):
    """
    Asks the AI to write a human-friendly explanation of the evaluation.
    This is what makes the system 'explainable' — not just a number.
    """
    filled_prompt = EXPLAIN_PROMPT.format(
        score=score_value,
        match_result=match_result_text
    )
    explanation = ask_llm(filled_prompt)
    return explanation


# =============================================================================
# FULL PIPELINE — RUNS ALL 4 STEPS IN ORDER
# =============================================================================

def run_screening(resume_text, job_description):
    """
    Runs the complete resume screening pipeline:
      Resume → Extract → Match → Score → Explain

    Returns a dictionary with all results so the UI can display them.
    """
    # Step 1: Extract skills from the resume
    extracted = step_extract(resume_text)

    # Step 2: Match extracted skills against job description
    matched = step_match(extracted, job_description)

    # Step 3: Get the score (just a number from the match JSON)
    score = step_score(matched)

    # Step 4: Generate a friendly explanation
    explanation = step_explain(score, matched)

    # Return everything in a neat dictionary
    return {
        "extracted": extracted,
        "matched": matched,
        "score": score,
        "explanation": explanation
    }
