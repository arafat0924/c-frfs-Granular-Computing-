<p align="center">
  <img src="docs/readme/banner.jpg" width="100%" alt="C-FRFS">
</p>

<h1 align="center">C-FRFS</h1>

<p align="center">Consensus fuzzy-rough feature selection for network intrusion detection, with a live demo you can run in the browser</p>

<p align="center">
  <img src="docs/readme/badge_python.svg">
  <img src="docs/readme/badge_sklearn.svg">
  <img src="docs/readme/badge_frlearn.svg">
  <img src="docs/readme/badge_modal.svg">
  <img src="docs/readme/badge_data.svg">
  <img src="docs/readme/badge_course.svg">
  <img src="docs/readme/badge_license.svg">
</p>

<p align="center"><b><a href="https://cfrfs.arafatcodes.dev">cfrfs.arafatcodes.dev</a></b></p>

<hr>

<h3 align="center">About</h3>

<table align="center">
  <tr>
    <td>
      <table>
        <tr><td>🎓 <b>Course</b></td><td>Granular Computing</td></tr>
        <tr><td>🐍 <b>Built with</b></td><td>Python, scikit-learn, fuzzy-rough-learn</td></tr>
        <tr><td>🛰️ <b>Data</b></td><td>NSL-KDD and CIC-IoT2023</td></tr>
        <tr><td>⚡ <b>Live demo</b></td><td><a href="https://cfrfs.arafatcodes.dev">cfrfs.arafatcodes.dev</a></td></tr>
        <tr><td>👥 <b>Made by</b></td><td>Md. Arafat Hosen and team</td></tr>
      </table>
    </td>
    <td align="center">
      <img src="docs/readme/phone.jpg" width="170" alt="The demo on a phone">
    </td>
  </tr>
</table>

<p align="justify">
A record of network traffic has dozens of columns, and most of them do not help to tell an attack from
normal traffic. Fuzzy-rough feature selection, FRFS for short, picks a small set of the original columns, so
the result stays readable for a person, which PCA cannot do. Its weak point is that it is unstable: give it
a different sample of the data and it picks different columns.
</p>

<p align="justify">
C-FRFS fixes that with a vote. It runs FRFS many times, each time on a small random sample, and keeps only
the columns that at least half of the runs picked. The web page runs the real code on cloud CPUs, so anyone
can press one button and watch the vote happen, then see how well the kept columns detect attacks.
</p>

<hr>

<h3 align="center">Screenshots</h3>

<table align="center">
  <tr>
    <td align="center"><img src="docs/readme/live_nsl.jpg" width="420"><br><sub>A live vote on NSL-KDD</sub></td>
    <td align="center"><img src="docs/readme/live_cic.jpg" width="420"><br><sub>A live vote on CIC-IoT2023</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/readme/results.jpg" width="420"><br><sub>All measured results</sub></td>
    <td align="center"><img src="docs/readme/method.jpg" width="420"><br><sub>How it works, in plain words</sub></td>
  </tr>
</table>

<hr>

<h3 align="center">How It Works</h3>

<p align="center">
  <img src="docs/readme/pipeline.svg" width="830" alt="The C-FRFS pipeline">
</p>

<p align="justify">
FRFS adds columns one at a time, always the one that makes the most records clearly belong to their class.
Its cost grows with the square of the row count, so every run uses only 300 rows. C-FRFS draws 30 such
samples, runs FRFS on each, counts how often every column was picked and keeps the ones picked in at least
half of the runs. To test it, we use 5-fold cross-validation on 20,000 rows with a decision tree and kNN, and
compare against all columns, a single FRFS run, mutual information, chi-squared and PCA.
</p>

<hr>

<h3 align="center">What We Found</h3>

<p align="center">
  <img src="docs/readme/findings.svg" width="830" alt="Stability and accuracy">
</p>

<p align="justify">
The vote does what it was built for. The kept columns are far more repeatable than the columns of a single
FRFS run: on NSL-KDD the folds agree 0.64 against 0.26, on CIC-IoT2023 0.85 against 0.23.
</p>

<p align="justify">
It does not make detection better. Using all columns still scores higher, because the vote keeps only about
three columns. We also found a flaw on the way: on 300 rows FRFS reaches its best score after about three
picks, and the library settles the remaining ties by column order. Most of the "12 selected columns" in our
first runs were simply the first columns in the file. We fixed it by breaking ties at random, and all the
numbers above come from the fixed runs. The live demo has a switch, so the old behaviour can be seen too.
</p>

<hr>

<h3 align="center">The Live Demo</h3>

<p align="justify">
The page itself is a set of static files. The <b>Run the vote</b> button calls a small API on
<a href="https://modal.com">Modal</a> that runs on 8 CPU cores, no GPU, because FRFS and the classifiers are
plain CPU code. It splits the data 80/20, runs the FRFS runs in parallel on the 80% and streams every
finished run to the page, so the bars fill up live. After the vote it trains a decision tree and kNN on the
kept columns and on all columns and scores both on the 20% the vote never saw. The server shuts down when
nobody uses it and takes about 20 seconds to wake up, so the page wakes it as soon as it opens.
</p>

<hr>

<h3 align="center">Run It</h3>

```bash
pip install -r requirements.txt

# NSL-KDD, about 19 MB
mkdir data
curl -L -o data/KDDTrain.txt "https://cdn.jsdelivr.net/gh/defcom17/NSL_KDD@master/KDDTrain+.txt"

python -m src.cfrfs                                     # quick self-test
python -m src.run_all --fixed --random-ties --runs 30   # the full experiment, about 25 min on a CPU
```

<p align="justify">
<code>src</code> holds the method, the data loaders, the baselines and
the experiment. <code>modal_app</code> holds the live demo: the run logic in <code>live.py</code> and the Modal
app in <code>cfrfs_modal.py</code>, deployed with <code>modal deploy -m modal_app.cfrfs_modal</code>.
<code>webapp</code> holds the page and <code>build_static.py</code>, which turns it into the static site, and
<code>scripts</code> downloads CIC-IoT2023 and draws the FRFS saturation curve.
The <code>results</code> folders keep every result table and chart, so no number in this file has to be
taken on trust.
</p>

<hr>

<h3 align="center">Data and References</h3>

<p align="justify">
The datasets are not included. NSL-KDD comes from Tavallaee et al., 2009, and CIC-IoT2023 from Neto et al.,
Sensors 23(13), 2023, sampled from a public copy on Hugging Face. NSL-KDD is not IoT traffic, so every IoT
claim rests on CIC-IoT2023. The method builds on Jensen and Shen, IEEE TFS 17(4), 2009 and IEEE TKDE 16(12),
2004, and uses fuzzy-rough-learn by Lenz et al., 2020.
</p>

<p align="justify">
<sub>Code under the MIT License. Font: Lexend, under the SIL Open Font License.</sub>
</p>

<hr>

<p align="center">Made for the Granular Computing course by <b>Md. Arafat Hosen</b> and team 🛡️</p>
