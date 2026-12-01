"""
Compare the Random Forest against simpler models, and show which features
it relies on. Uses exactly the setup the deployed game uses:
  - two classes (casual vs skilled)
  - features averaged over the last 3 lives of the same game
  - testing only on whole games the model never saw in training

To avoid one lucky split, the games are divided into 5 groups. Each model is
trained 5 times, each time tested on a different group, and the 5 scores are
averaged ("5-fold cross-validation, split by game").

Run on the Hub from the project folder:
    python compare_models.py
"""

import csv
from collections import defaultdict

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

FEATURES = ["life_ticks", "blue_eaten", "reaction_filled", "ate_blue",
            "near_ghost_ticks", "score_rate"]
WINDOW = 3          # same smoothing as the deployed controller
WINDOWS = [1, 2, 3, 5]   # for the smoothing check at the end


def row_feats(r):
    reaction = float(r["reaction_ticks"]) if r["reaction_ticks"] != "" else 600.0
    return {
        "life_ticks": float(r["life_ticks"]),
        "blue_eaten": float(r["blue_eaten"]),
        "reaction_filled": reaction,
        "ate_blue": float(r["ate_blue"]),
        "near_ghost_ticks": float(r["near_ghost_ticks"]),
        "score_rate": float(r["score_rate"]),
    }


def build_dataset(window=WINDOW, classes=2, path="player_data.csv"):
    games = defaultdict(list)
    for r in csv.DictReader(open(path)):
        games[r["game_id"]].append(r)
    X, y, groups = [], [], []
    for gid, lives in games.items():
        history = []
        for r in lives:
            history.append(row_feats(r))
            recent = history[-window:]
            X.append([np.mean([h[f] for h in recent]) for f in FEATURES])
            if classes == 3:
                y.append(r["band"])           # casual / middle / hardcore
            else:
                y.append("casual" if r["band"] == "casual" else "skilled")
            groups.append(gid)
    return np.array(X), np.array(y), np.array(groups)


MODELS = {
    "Always guess the commonest answer (baseline)": DummyClassifier(strategy="most_frequent"),
    "Logistic regression (one weighted score)": make_pipeline(StandardScaler(),
                                                              LogisticRegression(max_iter=1000)),
    "Single decision tree": DecisionTreeClassifier(random_state=0),
    "Random Forest (200 trees, used in the game)": RandomForestClassifier(n_estimators=200,
                                                                          random_state=0),
}


def main():
    X, y, groups = build_dataset()
    print(f"{len(y)} lives from {len(set(groups))} games "
          f"({(y == 'casual').sum()} casual, {(y == 'skilled').sum()} skilled)\n")

    folds = list(GroupKFold(n_splits=5).split(X, y, groups))

    print("Accuracy on unseen games (average of 5 splits, and lowest-highest):")
    for name, model in MODELS.items():
        scores = []
        for train, test in folds:
            model.fit(X[train], y[train])
            scores.append((model.predict(X[test]) == y[test]).mean())
        scores = np.array(scores) * 100
        print(f"  {name:<46} {scores.mean():5.1f}%   ({scores.min():.1f} - {scores.max():.1f})")

    print("\nRandom Forest by how many recent lives are averaged (same 5 splits):")
    for w in WINDOWS:
        Xw, yw, gw = build_dataset(window=w)
        scores = []
        for train, test in folds:
            m = RandomForestClassifier(n_estimators=200, random_state=0).fit(Xw[train], yw[train])
            scores.append((m.predict(Xw[test]) == yw[test]).mean())
        scores = np.array(scores) * 100
        print(f"  last {w} li{'fe ' if w == 1 else 'ves'}   {scores.mean():5.1f}%   ({scores.min():.1f} - {scores.max():.1f})")

    print("\nThree classes vs two (Random Forest, same 5 splits):")
    print("  (more classes is a harder task, so compare each with its own guessing baseline)")
    for classes in (3, 2):
        for w in (1, 3):
            Xc, yc, gc = build_dataset(window=w, classes=classes)
            base, forest_scores = [], []
            for train, test in folds:
                d = DummyClassifier(strategy="most_frequent").fit(Xc[train], yc[train])
                base.append((d.predict(Xc[test]) == yc[test]).mean())
                m = RandomForestClassifier(n_estimators=200, random_state=0).fit(Xc[train], yc[train])
                forest_scores.append((m.predict(Xc[test]) == yc[test]).mean())
            print(f"  {classes} classes, last {w} li{'fe ' if w == 1 else 'ves'}   forest "
                  f"{100 * np.mean(forest_scores):5.1f}%   guessing {100 * np.mean(base):5.1f}%")

    X3, y3, g3 = build_dataset(window=3, classes=3)
    labels = ["casual", "middle", "hardcore"]
    true_all, pred_all = [], []
    for train, test in folds:
        m = RandomForestClassifier(n_estimators=200, random_state=0).fit(X3[train], y3[train])
        true_all += list(y3[test])
        pred_all += list(m.predict(X3[test]))
    cm = confusion_matrix(true_all, pred_all, labels=labels)
    print("\nThree classes, last 3 lives: what each kind of life was called")
    print(f"  {'really was':<12}" + "".join(f"{'called ' + l:>17}" for l in labels))
    for l, row in zip(labels, cm):
        print(f"  {l:<12}" + "".join(f"{v:>17}" for v in row))

    forest = RandomForestClassifier(n_estimators=200, random_state=0).fit(X, y)
    print("\nWhat the Random Forest relies on (feature importance, adds up to 1):")
    for f, imp in sorted(zip(FEATURES, forest.feature_importances_), key=lambda p: -p[1]):
        print(f"  {f:<18} {imp:.3f}")


if __name__ == "__main__":
    main()
