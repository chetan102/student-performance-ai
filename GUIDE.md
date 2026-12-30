## Student Performance AI — Simple Visual Guide

Welcome! This guide explains the whole project in **everyday words** with **diagrams**—no coding knowledge needed.

---

### 1. What Does This Project Do?
Imagine a teacher wants to know **which students might struggle in the Final Exam** *before* the exam even happens.

This project looks at 5 clues we already know mid-semester:
1. **Attendance (%)** — How often the student comes to class
2. **Previous Exam Marks** — How they did in past exams
3. **Internal Assessment** — Class tests & quizzes
4. **Assignment Marks** — Homework & project scores
5. **Study Hours / Day** — How many hours they study daily

And then the AI **predicts their Final Exam Score** and gives **helpful tips**!

```mermaid
flowchart LR
    A["5 Student Clues\n(Attendance, Study Hours,\nInternal Marks, Assignments,\nPrevious Marks)"] --> B["Trained AI Brain\n(Random Forest)"]
    B --> C["Predicted Final Score\n(e.g. 81.5 / 100)"]
    B --> D["Grade Level\n(Excellent / Good /\nAverage / Needs Improvement)"]
    B --> E["Study Tips\n(What to improve now)"]
```

---

### 2. How Did the AI Learn? (The 2,000 Students)
We started with a messy spreadsheet of **2,040 past students** who already finished their exams.

```mermaid
flowchart TD
    R["Raw Spreadsheet\n(2,040 rows — messy!)"] --> C["Step 1: Clean Up\n• Remove 40 duplicates\n• Fill 300 blank cells\n• Fix 5 bad numbers"]
    C --> D["2,000 Clean Students"]
    D --> T1["1,600 Students\nUsed to TEACH the AI"]
    D --> T2["400 Students\nHidden for TESTING"]
    T1 --> M["AI Learns Patterns"]
    T2 --> V["Check: How close were\nthe AI's guesses?"]
```

---

### 3. Why Are There Two AI Models?
Think of guessing a student's score like asking teachers for advice:

```mermaid
flowchart LR
    subgraph DT ["Decision Tree (1 Teacher)"]
        Q1["Internal Marks > 70?"] -->|Yes| Q2["Study Hours > 4?"]
        Q1 -->|No| Q3["Lower Score"]
        Q2 -->|Yes| Q4["High Score"]
    end

    subgraph RF ["Random Forest (200 Teachers Voting)"]
        T1["Tree 1: 81"] --> AVG["Average Vote = 81.5\n(More Accurate!)"]
        T2["Tree 2: 83"] --> AVG
        T3["Tree 3..200: 80.5"] --> AVG
    end
```

- **Decision Tree:** Builds **1 flowchart** of yes/no rules. Gets the grade right **75%** of the time (off by `±4.17` marks on average).
- **Random Forest:** Builds **200 flowcharts** and averages their votes so mistakes cancel out. Gets the grade right **80%** of the time (off by `±3.48` marks on average).

---

### 4. What Each Part of the Website (UI) Does

```mermaid
flowchart TB
    TOP["Top Dashboard\n• 4 Big Numbers (2,000 Students, Avg Score, RF 80%, DT 75%)\n• 4 Key Findings Cards (What matters most!)"]
    TOP --> TAB1["Tab 1: Data & Cleaning\nSee the messy raw data vs.\nthe 2,000 clean students"]
    TOP --> TAB2["Tab 2: Visual Analysis\n4 charts showing how study hours\n& attendance boost scores"]
    TOP --> TAB3["Tab 3: AI Accuracy & Proof\nCompare Random Forest vs. Decision Tree\non 15 real students side-by-side"]
    TOP --> TAB4["Tab 4: Live Score Predictor\nMove sliders or upload a CSV of new\nstudents to predict their scores"]
```

- **Tab 1 — Data & Cleaning:** Proves the system automatically cleans messy school spreadsheets (removes duplicates, fills blanks, fixes typos).
- **Tab 2 — Visual Analysis (Charts):** Shows **Correlation** (which habits go up together), **Grade Counts**, and **Trend Lines** for Study Hours and Attendance.
- **Tab 3 — AI Accuracy & Proof:** Shows which factor matters most (**Internal Assessment = 75%**) and puts **Actual Final Score** next to **Random Forest Pred** and **Decision Tree Pred** so you can see the proof yourself.
- **Tab 4 — Live Score Predictor:** Pick an AI model, move the 5 sliders for any student, or drag-and-drop a CSV (or click the 50-student sample checkbox) to predict scores in bulk and download the results!
