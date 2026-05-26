"""
IPL Powerplay (overs 0-5) score predictor.
Uses recency-weighted hierarchical priors + LightGBM ensemble.
"""
from __future__ import annotations
import os, warnings
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


class MyModel:
    def __init__(self):
        self.global_mean = 50.0
        self.recent_mean = 57.0
        self.id_to_name: Dict[str, str] = {}
        self.name_to_deliv: Dict[str, str] = {}
        self.deliv_to_id: Dict[str, str] = {}
        self.venue_stats: Dict[str, Tuple] = {}
        self.team_bat_stats: Dict[str, Tuple] = {}
        self.team_bowl_stats: Dict[str, Tuple] = {}
        self.matchup_stats: Dict[str, Tuple] = {}
        self.venue_inn_stats: Dict[str, Tuple] = {}
        self.venue_bat_stats: Dict[str, Tuple] = {}
        self.innings_stats: Dict[str, Tuple] = {}
        self.batsman_stats: Dict[str, Tuple] = {}
        self.bowler_stats: Dict[str, Tuple] = {}
        self.batsman_recent: Dict[str, Tuple] = {}
        self.bowler_recent: Dict[str, Tuple] = {}
        self._venue_norm: Dict[str, str] = {}
        self._lgb = None
        self._xgb = None
        self._feat_cols: List[str] = []
        self._season_max = 2025

    @staticmethod
    def _safe_csv(path):
        try:
            if os.path.exists(path):
                return pd.read_csv(path)
        except Exception:
            pass
        return None

    @staticmethod
    def _parse_ids(val) -> List[str]:
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return []
        s = str(val).strip().strip('"').strip("'")
        if not s:
            return []
        out = []
        for p in s.split(","):
            t = p.strip()
            if t.endswith(".0"):
                t = t[:-2]
            if t:
                out.append(t)
        return out

    @staticmethod
    def _norm_venue(v):
        s = str(v or "").strip().lower()
        s = " ".join(s.split())
        for ch in "\"''":
            s = s.replace(ch, "")
        return s

    def _resolve_venue(self, v):
        raw = str(v or "").strip()
        if not raw:
            return raw
        if raw in self.venue_stats:
            return raw
        n = self._norm_venue(raw)
        c = self._venue_norm.get(n)
        return c if c else raw

    def _build_player_mapping(self, players_df, deliveries_df):
        """Build mapping: player_id -> deliveries_name."""
        if players_df is None or players_df.empty:
            return
        id_to_full = {}
        id_to_team = {}
        for _, r in players_df.iterrows():
            raw_id = r.get("ID")
            if pd.isna(raw_id):
                continue
            try:
                sid = str(int(raw_id))
            except (ValueError, TypeError):
                sid = str(raw_id).strip()
                if sid.endswith(".0"):
                    sid = sid[:-2]
            name = str(r.get("Player_Name", ""))
            team = str(r.get("Team", ""))
            id_to_full[sid] = name
            id_to_team[sid] = team
            self.id_to_name[sid] = name

        if deliveries_df is None or deliveries_df.empty:
            return

        # Get unique batsmen/bowlers per team from deliveries
        team_players: Dict[str, set] = {}
        for col in ["batsman", "bowler"]:
            if col not in deliveries_df.columns:
                continue
            tcol = "batting_team" if col == "batsman" else "bowling_team"
            if tcol not in deliveries_df.columns:
                continue
            pairs = deliveries_df[[col, tcol]].drop_duplicates()
            for _, r in pairs.iterrows():
                t = str(r[tcol])
                p = str(r[col])
                team_players.setdefault(t, set()).add(p)

        def last_name(n):
            parts = n.strip().split()
            return parts[-1].lower() if parts else ""

        def first_init(n):
            parts = n.strip().split()
            if not parts:
                return ""
            return parts[0][0].upper() if parts[0] else ""

        # Match by team + last name
        for pid, full_name in id_to_full.items():
            team = id_to_team.get(pid, "")
            candidates = team_players.get(team, set())
            ln = last_name(full_name)
            if not ln:
                continue
            matches = [c for c in candidates if last_name(c) == ln]
            if len(matches) == 1:
                self.name_to_deliv[pid] = matches[0]
                self.deliv_to_id[matches[0]] = pid
            elif len(matches) > 1:
                fi = first_init(full_name)
                exact = [c for c in matches if first_init(c) == fi]
                if exact:
                    self.name_to_deliv[pid] = exact[0]
                    self.deliv_to_id[exact[0]] = pid
                else:
                    self.name_to_deliv[pid] = matches[0]
                    self.deliv_to_id[matches[0]] = pid

    def _player_key(self, pid: str) -> str:
        """Convert player ID to deliveries-style name for lookup."""
        s = str(pid).strip()
        if s.endswith(".0"):
            s = s[:-2]
        return self.name_to_deliv.get(s, self.id_to_name.get(s, s))

    @staticmethod
    def _weighted_stats(df, gcols, ycol, wcol):
        t = df[list(gcols) + [ycol, wcol]].copy()
        t["_wy"] = t[ycol].astype(float) * t[wcol].astype(float)
        t["_w2"] = t[wcol].astype(float) ** 2
        ag = t.groupby(gcols, dropna=False).agg(
            sw=(wcol, "sum"), swy=("_wy", "sum"), sw2=("_w2", "sum"),
            cnt=(ycol, "count"), raw_mean=(ycol, "mean"), raw_std=(ycol, "std")
        ).reset_index()
        out = {}
        for _, r in ag.iterrows():
            sw = float(r["sw"])
            if sw <= 0:
                continue
            mu = float(r["swy"]) / sw
            n_eff = (sw * sw) / float(r["sw2"]) if float(r["sw2"]) > 0 else 0
            k = "||".join(str(r[c]) for c in gcols)
            out[k] = (float(r["raw_mean"]), int(r["cnt"]), mu, n_eff, float(r.get("raw_std", 0) or 0))
        return out

    @staticmethod
    def _blend(prior, mean, count, alpha):
        if count <= 0:
            return prior
        w = count / (count + alpha)
        return (1 - w) * prior + w * mean

    @staticmethod
    def _blend_w(prior, mean, n_eff, alpha):
        if n_eff <= 0:
            return prior
        w = n_eff / (n_eff + alpha)
        return (1 - w) * prior + w * mean

    def _anchor(self, venue, inn, bat, bowl, bat_ids, bowl_ids):
        """Hierarchical recency-weighted anchor prediction."""
        gm = self.recent_mean
        # Venue
        v = self.venue_stats.get(venue)
        pred = self._blend_w(gm, v[2], v[3], 10) if v else gm
        # Innings
        i = self.innings_stats.get(str(inn))
        pred = self._blend_w(pred, i[2], i[3], 6) if i else pred
        # Batting team
        b = self.team_bat_stats.get(bat)
        pred = self._blend_w(pred, b[2], b[3], 12) if b else pred
        # Bowling team
        bw = self.team_bowl_stats.get(bowl)
        pred = self._blend_w(pred, bw[2], bw[3], 12) if bw else pred
        # Matchup
        mk = f"{bat}||{bowl}"
        mu = self.matchup_stats.get(mk)
        if mu and mu[1] >= 2:
            pred = self._blend_w(pred, mu[2], min(mu[3], 12), 18)
        # Venue x innings
        vi = self.venue_inn_stats.get(f"{venue}||{inn}")
        if vi and vi[1] >= 3:
            pred = self._blend_w(pred, vi[2], min(vi[3], 10), 10)
        # Venue x batting
        vb = self.venue_bat_stats.get(f"{venue}||{bat}")
        if vb and vb[1] >= 2:
            pred = self._blend_w(pred, vb[2], min(vb[3], 8), 12)
        # Player adjustments - openers have HUGE impact on PP scores
        typical_bat = 8.5
        bat_adj = 0.0
        n_bat = 0
        for i_b, pid in enumerate(bat_ids[:3]):
            pk = self._player_key(pid)
            bs = self.batsman_recent.get(pk) or self.batsman_stats.get(pk)
            if bs and bs[1] >= 2:
                delta = bs[0] - typical_bat
                wt = 1.4 if i_b < 2 else 0.7  # Openers matter much more
                bat_adj += wt * self._blend(0, delta, bs[1], 12)
                n_bat += 1
        if n_bat > 0:
            bat_adj /= n_bat
            pred += bat_adj * 1.5  # Strong opener impact

        typical_bowl = 10.0
        bowl_adj = 0.0
        n_bowl = 0
        for pid in bowl_ids[:4]:
            pk = self._player_key(pid)
            bs = self.bowler_recent.get(pk) or self.bowler_stats.get(pk)
            if bs and bs[1] >= 2:
                delta = typical_bowl - bs[0]
                bowl_adj += self._blend(0, delta, bs[1], 14)
                n_bowl += 1
        if n_bowl > 0:
            bowl_adj /= n_bowl
            pred += bowl_adj * 1.0

        return float(np.clip(pred, 15, 120))

    def _build_features(self, venue, inn, bat, bowl, bat_ids, bowl_ids, anchor_val):
        gm = self.recent_mean
        feats = {}
        feats["f_anchor"] = anchor_val
        feats["f_inn"] = float(inn)
        feats["f_season"] = float(self._season_max - 2008)

        def add_stats(prefix, stats):
            if stats:
                feats[f"f_{prefix}_mean"] = stats[0]
                feats[f"f_{prefix}_cnt"] = float(stats[1])
                feats[f"f_{prefix}_wmean"] = stats[2]
                feats[f"f_{prefix}_std"] = stats[4] if len(stats) > 4 else 0
            else:
                feats[f"f_{prefix}_mean"] = gm
                feats[f"f_{prefix}_cnt"] = 0.0
                feats[f"f_{prefix}_wmean"] = gm
                feats[f"f_{prefix}_std"] = 0.0

        v = self._resolve_venue(venue)
        add_stats("ven", self.venue_stats.get(v))
        add_stats("bat", self.team_bat_stats.get(bat))
        add_stats("bowl", self.team_bowl_stats.get(bowl))
        add_stats("mu", self.matchup_stats.get(f"{bat}||{bowl}"))
        add_stats("vi", self.venue_inn_stats.get(f"{v}||{inn}"))
        add_stats("vb", self.venue_bat_stats.get(f"{v}||{bat}"))

        # Batsman lineup features
        bat_avgs, bat_recent_avgs = [], []
        for pid in bat_ids[:3]:
            pk = self._player_key(pid)
            bs = self.batsman_stats.get(pk)
            br = self.batsman_recent.get(pk)
            if bs and bs[1] >= 2:
                bat_avgs.append(bs[0])
            if br and br[1] >= 2:
                bat_recent_avgs.append(br[2])
        feats["f_bat_line_avg"] = float(np.mean(bat_avgs)) if bat_avgs else 8.0
        feats["f_bat_line_n"] = float(len(bat_avgs))
        feats["f_bat_line_recent"] = float(np.mean(bat_recent_avgs)) if bat_recent_avgs else 8.0
        feats["f_bat_line_max"] = float(max(bat_avgs)) if bat_avgs else 8.0

        # Bowler lineup features
        bowl_avgs, bowl_recent_avgs = [], []
        for pid in bowl_ids[:4]:
            pk = self._player_key(pid)
            bs = self.bowler_stats.get(pk)
            br = self.bowler_recent.get(pk)
            if bs and bs[1] >= 2:
                bowl_avgs.append(bs[0])
            if br and br[1] >= 2:
                bowl_recent_avgs.append(br[2])
        feats["f_bowl_line_avg"] = float(np.mean(bowl_avgs)) if bowl_avgs else 10.0
        feats["f_bowl_line_n"] = float(len(bowl_avgs))
        feats["f_bowl_line_recent"] = float(np.mean(bowl_recent_avgs)) if bowl_recent_avgs else 10.0
        feats["f_bowl_line_min"] = float(min(bowl_avgs)) if bowl_avgs else 10.0

        feats["f_log_ven_n"] = float(np.log1p(feats["f_ven_cnt"]))
        feats["f_log_mu_n"] = float(np.log1p(feats["f_mu_cnt"]))
        feats["f_bat_bowl_diff"] = feats["f_bat_wmean"] - feats["f_bowl_wmean"]

        return feats

    def fit(self, deliveries_df, players_df=None, matches_df=None):
        if players_df is None or getattr(players_df, "empty", True):
            players_df = self._safe_csv("/app/training_data/ipl_players_uniqueid.csv")
        if matches_df is None or getattr(matches_df, "empty", True):
            matches_df = self._safe_csv("/app/training_data/matches_updated_ipl_upto_2025.csv")

        # Build player ID -> deliveries name mapping
        self._build_player_mapping(players_df, deliveries_df)

        if deliveries_df is None or getattr(deliveries_df, "empty", True):
            return self

        needed = {"matchId", "inning", "over", "batting_team", "bowling_team",
                  "batsman", "bowler", "batsman_runs", "extras"}
        if not needed.issubset(set(deliveries_df.columns)):
            return self

        pp = deliveries_df.loc[deliveries_df["over"] < 6, list(needed)].copy()
        pp["total_runs"] = pp["batsman_runs"].astype(float) + pp["extras"].astype(float)

        # Add date info
        if "date" in deliveries_df.columns:
            pp["date"] = deliveries_df.loc[pp.index, "date"]
        elif matches_df is not None and not matches_df.empty and {"matchId", "date"}.issubset(matches_df.columns):
            md = matches_df[["matchId", "date"]].drop_duplicates("matchId")
            pp = pp.merge(md, on="matchId", how="left")

        pp["dt"] = pd.to_datetime(pp.get("date"), errors="coerce")

        # Venue mapping
        venue_map = {}
        if matches_df is not None and not matches_df.empty and {"matchId", "venue"}.issubset(matches_df.columns):
            venue_map = dict(zip(matches_df["matchId"], matches_df["venue"].astype(str)))

        # Build innings-level table
        innings = pp.groupby(["matchId", "inning"], as_index=False).agg(
            batting_team=("batting_team", "first"),
            bowling_team=("bowling_team", "first"),
            pp_runs=("total_runs", "sum"),
            dt=("dt", "min"),
        )
        innings["venue"] = innings["matchId"].map(venue_map).fillna("").astype(str)
        innings["season"] = innings["dt"].dt.year.fillna(2008).astype(int)
        self._season_max = int(innings["season"].max()) if len(innings) else 2025

        # Recency weights - ~120 day half-life, strong emphasis on recent
        tmax = innings["dt"].max()
        if pd.isna(tmax):
            innings["w"] = 1.0
        else:
            age = (tmax - innings["dt"]).dt.days.astype(float)
            age = age.fillna(age.median() if np.isfinite(age.median()) else 365)
            innings["w"] = np.exp(-np.maximum(age, 0) / 120.0)

        # Build venue canonical map
        vc = innings["venue"].value_counts()
        for raw, cnt in vc.items():
            if not raw or raw == "nan":
                continue
            n = self._norm_venue(raw)
            prev = self._venue_norm.get(n)
            if prev is None or cnt > vc.get(prev, 0):
                self._venue_norm[n] = raw

        # Global means
        self.global_mean = float(innings["pp_runs"].mean())
        sw = innings["w"].sum()
        self.recent_mean = float((innings["pp_runs"] * innings["w"]).sum() / sw) if sw > 0 else self.global_mean

        # Build all lookup tables with recency weighting
        self.venue_stats = self._weighted_stats(innings, ["venue"], "pp_runs", "w")
        self.innings_stats = self._weighted_stats(innings, ["inning"], "pp_runs", "w")
        self.team_bat_stats = self._weighted_stats(innings, ["batting_team"], "pp_runs", "w")
        self.team_bowl_stats = self._weighted_stats(innings, ["bowling_team"], "pp_runs", "w")
        self.matchup_stats = self._weighted_stats(innings, ["batting_team", "bowling_team"], "pp_runs", "w")
        self.venue_inn_stats = self._weighted_stats(innings, ["venue", "inning"], "pp_runs", "w")
        self.venue_bat_stats = self._weighted_stats(innings, ["venue", "batting_team"], "pp_runs", "w")

        # Per-player stats (batsman runs per innings)
        bat_inn = pp.groupby(["matchId", "inning", "batsman"], as_index=False).agg(
            bat_runs=("batsman_runs", "sum")
        )
        biw = innings[["matchId", "inning", "w"]].copy()
        bat_inn = bat_inn.merge(biw, on=["matchId", "inning"], how="left")
        bat_inn["w"] = bat_inn["w"].fillna(1.0)
        self.batsman_stats = self._weighted_stats(bat_inn, ["batsman"], "bat_runs", "w")

        # Recent batsman stats (last 3 seasons)
        recent_mask = innings["season"] >= (self._season_max - 2)
        recent_ids = set(innings.loc[recent_mask, "matchId"])
        bat_recent = bat_inn[bat_inn["matchId"].isin(recent_ids)]
        if len(bat_recent) > 0:
            self.batsman_recent = self._weighted_stats(bat_recent, ["batsman"], "bat_runs", "w")

        # Per-bowler stats
        bowl_inn = pp.groupby(["matchId", "inning", "bowler"], as_index=False).agg(
            bowl_conceded=("total_runs", "sum")
        )
        bowl_inn = bowl_inn.merge(biw, on=["matchId", "inning"], how="left")
        bowl_inn["w"] = bowl_inn["w"].fillna(1.0)
        self.bowler_stats = self._weighted_stats(bowl_inn, ["bowler"], "bowl_conceded", "w")

        bowl_recent = bowl_inn[bowl_inn["matchId"].isin(recent_ids)]
        if len(bowl_recent) > 0:
            self.bowler_recent = self._weighted_stats(bowl_recent, ["bowler"], "bowl_conceded", "w")

        # Get batsmen/bowler lists per innings for training features
        bat_lists = pp.groupby(["matchId", "inning"])["batsman"].apply(
            lambda s: list(dict.fromkeys(s.astype(str)))
        ).reset_index()
        bowl_lists = pp.groupby(["matchId", "inning"])["bowler"].apply(
            lambda s: list(dict.fromkeys(s.astype(str)))
        ).reset_index()
        meta = innings.merge(bat_lists, on=["matchId", "inning"], how="left")
        meta = meta.merge(bowl_lists, on=["matchId", "inning"], how="left")
        meta["batsman"] = meta["batsman"].apply(lambda x: x if isinstance(x, list) else [])
        meta["bowler"] = meta["bowler"].apply(lambda x: x if isinstance(x, list) else [])

        # Build training features
        rows = []
        anchors = []
        for _, r in meta.iterrows():
            venue = str(r["venue"])
            inn = int(r["inning"])
            bat = str(r["batting_team"])
            bowl = str(r["bowling_team"])
            bats = r["batsman"][:3]
            bows = r["bowler"][:4]
            # For training, batsman/bowler are already in deliveries name format
            # so we use them directly (reverse lookup via deliv_to_id)
            bat_ids_for_feat = [self.deliv_to_id.get(b, b) for b in bats]
            bowl_ids_for_feat = [self.deliv_to_id.get(b, b) for b in bows]
            anch = self._anchor(venue, inn, bat, bowl, bat_ids_for_feat, bowl_ids_for_feat)
            feats = self._build_features(venue, inn, bat, bowl, bat_ids_for_feat, bowl_ids_for_feat, anch)
            feats["pp_runs"] = float(r["pp_runs"])
            feats["_w"] = float(r["w"])
            rows.append(feats)
            anchors.append(anch)

        if not rows:
            return self

        train_df = pd.DataFrame(rows)
        feat_cols = [c for c in train_df.columns if c.startswith("f_")]
        self._feat_cols = feat_cols

        # Train LightGBM on residuals + XGBoost on raw scores
        try:
            import lightgbm as lgb
        except ImportError:
            lgb = None
        try:
            import xgboost as xgb
        except ImportError:
            xgb = None

        y_raw = train_df["pp_runs"].values
        anchor_arr = np.array(anchors, dtype=float)
        y_res = y_raw - anchor_arr
        X = train_df[feat_cols].replace([np.inf, -np.inf], np.nan).fillna(0).values
        w = train_df["_w"].values

        n = len(y_res)
        if n < 200:
            return self

        # Train LightGBM on residuals with fixed rounds (no early stopping)
        if lgb is not None:
            train_ds = lgb.Dataset(X, label=y_res, weight=w, feature_name=feat_cols)
            params = {
                "objective": "huber", "alpha": 8.0,
                "metric": "mae", "verbosity": -1,
                "learning_rate": 0.02, "num_leaves": 24,
                "min_data_in_leaf": 40, "feature_fraction": 0.75,
                "bagging_fraction": 0.75, "bagging_freq": 1,
                "lambda_l1": 0.2, "lambda_l2": 1.0, "max_depth": 4,
            }
            self._lgb = lgb.train(params, train_ds, num_boost_round=200)

        # Train XGBoost on raw scores
        self._xgb = None
        if xgb is not None:
            dtrain = xgb.DMatrix(X, label=y_raw, weight=w, feature_names=feat_cols)
            xgb_params = {
                "objective": "reg:pseudohuber",
                "eval_metric": "mae", "verbosity": 0,
                "learning_rate": 0.03, "max_depth": 4,
                "min_child_weight": 40, "subsample": 0.75,
                "colsample_bytree": 0.75, "lambda": 2.0, "alpha": 0.5,
            }
            self._xgb = xgb.train(xgb_params, dtrain, num_boost_round=250)

        self._anchor_arr = anchor_arr
        return self

    def predict(self, test_df):
        df = test_df.copy()
        # Normalize column names
        rename = {}
        for c in df.columns:
            cl = c.strip().lower()
            if "bowler" in cl and "player" in cl and "id" in cl:
                rename[c] = "bowler_ids_raw"
            elif "batsman" in cl and "player" in cl and "id" in cl:
                rename[c] = "batsman_ids_raw"
        if rename:
            df = df.rename(columns=rename)

        preds = []
        for _, row in df.iterrows():
            venue = str(row.get("venue", "") or "")
            inn = int(row.get("innings", row.get("inning", 1)) or 1)
            bat = str(row.get("batting_team", "") or "")
            bowl = str(row.get("bowling_team", "") or "")
            b_ids = self._parse_ids(row.get("batsman_ids_raw", row.get("Batsman's Player Id")))
            o_ids = self._parse_ids(row.get("bowler_ids_raw", row.get("Bowler's Player id (opponent)")))

            venue = self._resolve_venue(venue)
            anchor = self._anchor(venue, inn, bat, bowl, b_ids, o_ids)

            feats = self._build_features(venue, inn, bat, bowl, b_ids, o_ids, anchor)
            x_arr = np.array([[float(feats.get(c, 0)) for c in self._feat_cols]])

            preds_list = [anchor]  # Always have anchor
            weights = [0.5]

            if self._lgb is not None and self._feat_cols:
                residual = float(self._lgb.predict(x_arr)[0])
                residual = float(np.clip(residual, -25, 25))
                preds_list.append(anchor + residual)
                weights.append(0.25)

            xgb_model = getattr(self, "_xgb", None)
            if xgb_model is not None and self._feat_cols:
                try:
                    import xgboost as xgb
                    dm = xgb.DMatrix(x_arr, feature_names=self._feat_cols)
                    xgb_pred = float(xgb_model.predict(dm)[0])
                    preds_list.append(xgb_pred)
                    weights.append(0.25)
                except Exception:
                    pass

            w_arr = np.array(weights)
            w_arr = w_arr / w_arr.sum()
            pred = float(np.dot(w_arr, preds_list))

            pred = float(np.clip(pred, 15, 120))
            preds.append({"id": row["id"], "predicted_score": int(pred)})

        return pd.DataFrame(preds, columns=["id", "predicted_score"])
