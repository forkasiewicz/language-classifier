# Which language is this? A detector built from letters

**Final project · Introduction to Python and Machine Learning · Team 8**

Team members: **Kacper Forkasiewicz, Oskar Jablonski, Itan Cotin**

Website: *(link added after deployment on Streamlit Community Cloud)*

---

## A. Our question and our hypothesis

**Question:** Can we recognise the language of a text only from how often each letter
appears in it — without knowing anything else about the text?

We test this on 5 languages: **Polish, English, German, Spanish and French**, using
short pieces of text (~100 characters).

**Our hypothesis (written before we looked at any data — GitHub saves the date of this commit):**

1. Languages with very distinctive letters should be easy to recognise. We expect
   **Polish** (ą, ę, ó, ź, ż, sz…) to be the easiest, and we expect the detector to
   recognise it with **> 90% accuracy** on ~100-character pieces.
2. **Closely related languages should be harder.** French and Spanish share most of
   their letter inventory, so we expect them to be the pair that gets confused most
   often, and to have **lower accuracy** than the other languages.
3. **Less text = worse detection.** We expect accuracy to drop strongly when the
   pieces are shorter (10–20 characters), because a short piece may not contain the
   rare letters that give the language away.
4. A simple **logistic regression** on letter frequencies should already work well;
   a neural network may help a little, but probably not dramatically on ~750 rows.
