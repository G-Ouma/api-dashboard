# Daily Habit Coach

**Does last night's sleep, water and gym session predict whether I hit 10,000 steps today?**

A small experiment from September 2026. It trains a random forest on a daily log (`smp_log.csv`: hours of sleep, glasses of water, bench press weight and steps), predicts "hit" or "miss" for new days with a confidence, and asks Gemini for a short coaching line per day. Then it prints a report comparing the hit and miss days.

## What it shows

- A scikit-learn classifier trained and saved with joblib
- Treating model confidence carefully: the prompt tells Gemini never to call a prediction certain and not to invent data
- One batched Gemini call for a week of days instead of one call each, and a fallback to plain model results when Gemini is unavailable

## Run it

```powershell
pip install pandas numpy scikit-learn joblib google-genai python-dotenv
python AIPowerApp.py
```

Put `GEMINI_API_KEY` in a `.env` file. Without it, the report still prints with the model's predictions only.

## Limits

- 27 days of data is far too little to trust the model. It's a learning exercise, not advice.
- The model is tested on a random 20% split but the score isn't printed, and the new days are written into the script.
- The repository name is left over from an earlier idea.

## Improvements I'd make next

- Print the test accuracy and compare it with simply guessing the most common outcome.
- Read new days from the CSV or a small form instead of the script.
- Keep logging for a few months before reading anything into the results.
