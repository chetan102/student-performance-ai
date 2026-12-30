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

- **Top of the Page (Overview & Key Findings):**
  - **What you see:** 4 big summary numbers (**2,000 Students**, **Average Final Score**, **Random Forest 80%**, **Decision Tree 75%**) and 4 **Key Findings** cards showing what helps students score higher (like studying 5+ hours or having 75%+ attendance).
  - **What you can do:** Glance at these cards to immediately understand the biggest lessons from the 2,000 students before clicking any tabs.

- **Tab 1 — Data & Cleaning (The Spreadsheet):**
  - **What you see:** A report showing how many messy things were fixed (**40 duplicates removed**, **300 blank cells filled**, **5 bad numbers fixed**) and the full table of students.
  - **What you can do:**
    - Switch between **Cleaned Data (2,000 Students)** and **Raw Data Before Cleaning (2,040 Rows)** to see the "before and after".
    - Filter students by **Performance Level** (*Excellent*, *Good*, *Average*, or *Needs Improvement*).
    - Click **"View Statistical Summary"** to see the lowest, highest, and average scores.

- **Tab 2 — Visual Analysis (The Picture Charts):**
  - **What you see:** 4 easy-to-read charts instead of boring numbers:
    1. **Correlation Chart:** Darker blue boxes on the bottom row show which habits have the strongest link to high exam scores.
    2. **Grade Groups Chart:** Counts how many students landed in each grade group.
    3. **Study Hours Line:** Shows scores going up as daily study hours go up.
    4. **Attendance Line:** Shows how coming to class more often helps avoid low scores.
  - **What you can do:** Read the short 1-line explanation under each chart to spot the patterns in seconds.

- **Tab 3 — AI Accuracy & Proof (The Report Card for Our AI):**
  - **What you see:** A side-by-side scorecard comparing **Random Forest** vs. **Decision Tree**, a **"What Matters Most?"** bar chart, an error chart, and a **"Real Proof"** table.
  - **What you can do:**
    - Check which AI model made fewer mistakes (**Random Forest** wins!).
    - Look at the **Real Proof** table to compare **15 real students' Actual Final Scores** right next to what both AI models guessed.

- **Tab 4 — Live Score Predictor (Try It Yourself!):**
  - **What you see:** 5 interactive sliders on the left, a live **Prediction Result** card on the right, and a **Batch Prediction** box at the bottom.
  - **What you can do:**
    - **Pick an AI Model** from the dropdown (**Random Forest** or **Decision Tree**).
    - **Move the 5 sliders** (Attendance, Previous Marks, Internal Marks, Assignments, Study Hours) to invent any student—the predicted score, grade level, and personalized **study tips** update right away!
    - **Test many students at once:** Drag and drop a CSV file, or simply tick the **"Or test immediately with the 50 sample demo students"** checkbox to predict 50 students in 1 click and download the results as a CSV!
