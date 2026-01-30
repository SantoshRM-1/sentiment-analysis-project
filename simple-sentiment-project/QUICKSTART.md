# 🚀 QUICK START GUIDE

Follow these simple steps to run the project!

## Step 1: Install Requirements

Open your terminal and run:

```bash
pip install -r requirements.txt
```

This installs all the needed libraries.

---

## Step 2: Download the Dataset

1. Go to: https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews
2. Click "Download" (you might need to create a free Kaggle account)
3. Extract the zip file
4. Copy `Reviews.csv` into this project folder

Your folder should look like:
```
simple-sentiment-project/
├── Reviews.csv  ← The file you downloaded
├── sentiment_analysis.py
├── dashboard.py
├── requirements.txt
└── ...
```

---

## Step 3: Run the Analysis

In your terminal, run:

```bash
python sentiment_analysis.py
```

This will:
- Load and analyze 10,000 reviews
- Create visualizations (saved in `visualizations/` folder)
- Train a machine learning model
- Save the model for later use

**Time**: Takes about 1-2 minutes

---

## Step 4: Launch the Dashboard

After the analysis is complete, run:

```bash
streamlit run dashboard.py
```

Your browser will automatically open with the interactive dashboard!

You can now:
- Type any review and see if it's positive or negative
- View all the visualizations
- Test the model with examples

---

## 🎉 That's It!

You now have a complete sentiment analysis project!

### What to Do Next:

1. **Customize**: Change the number of reviews analyzed (edit line 35 in `sentiment_analysis.py`)
2. **GitHub**: Upload to GitHub to show employers
3. **Improve**: Try different ML models or add more features

### Need Help?

- Check if all files are in the right folder
- Make sure `Reviews.csv` is downloaded
- Try running `pip install -r requirements.txt` again

---

## 📝 Tips for GitHub

When uploading to GitHub:

1. Don't upload `Reviews.csv` (it's too large)
2. Add a `.gitignore` file with:
   ```
   Reviews.csv
   *.pkl
   __pycache__/
   visualizations/
   ```
3. Take screenshots of your visualizations to add to README
4. Write about what you learned in the README

Good luck! 🌟
