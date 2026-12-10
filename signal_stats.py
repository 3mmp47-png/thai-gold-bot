from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

from config import SPREAD_THB
from gold_data import TradeSignal

BASE_DIR = Path(__file__).parent
STATS_FILE = BASE_DIR / "signal_stats.json"
ROUNDS_CSV = BASE_DIR / "signal_rounds.csv"


def _load_stats() -> dict:
    if STATS_FILE.exists():
        try:
            with open(STATS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {"active_round": None, "completed_rounds": [], "next_round_id": 1}


def _save_stats(data: dict) -> None:
    with open(STATS_FILE, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _append_round_csv(round_obj: dict) -> None:
    file_exists = ROUNDS_CSV.exists()
    fieldnames = [
        "round_id",
        "setup_name",
        "confidence",
        "entry_time",
        "entry_price",
        "exit_time",
        "exit_price",
        "exit_reason",
        "gross_pnl",
        "spread_cost",
        "net_pnl",
        "result",
    ]
    with open(ROUNDS_CSV, "a", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: round_obj.get(k, "") for k in fieldnames})


def get_active_round() -> Optional[dict]:
    return _load_stats().get("active_round")


def open_signal_round_if_idle(signal: TradeSignal) -> Optional[dict]:
    """
    Automatic BUY-to-SELL Round Tracker:
    Whenever the bot triggers a BUY alert and no round is currently open,
    automatically start counting 1 new round until it reaches SELL / TP / Trailing / SL.
    """
    if signal.action != "BUY":
        return None

    data = _load_stats()
    if data.get("active_round") is not None:
        return None  # Already tracking an open round

    round_id = data.get("next_round_id", 1)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    active = {
        "round_id": round_id,
        "setup_name": signal.setup_name or "BUY Signal",
        "confidence": signal.confidence,
        "entry_time": now_str,
        "entry_price": round(float(signal.thai_gold_price), 2),
        "tp": round(float(signal.take_profit), 2),
        "sl": round(float(signal.stop_loss), 2),
        "trail_trigger": round(float(signal.trail_trigger), 2),
        "trail_lock": round(float(signal.trail_lock), 2),
        "trailing_locked": False,
    }
    data["active_round"] = active
    data["next_round_id"] = round_id + 1
    _save_stats(data)
    return active


def evaluate_active_round(
    current_price: float,
    bar_high: Optional[float] = None,
    bar_low: Optional[float] = None,
    signal_action: str = "HOLD",
) -> tuple[Optional[dict], Optional[str]]:
    """
    Evaluate the currently active BUY round against live price / latest bar High & Low.
    Returns (closed_round_or_None, telegram_notification_text_or_None).
    """
    data = _load_stats()
    active = data.get("active_round")
    if active is None:
        return None, None

    high_p = max(float(current_price), float(bar_high)) if bar_high is not None else float(current_price)
    low_p = min(float(current_price), float(bar_low)) if bar_low is not None else float(current_price)
    entry_p = float(active["entry_price"])
    tp = float(active["tp"])
    sl = float(active["sl"])
    trail_trig = float(active.get("trail_trigger", 0.0))
    trail_lock = float(active.get("trail_lock", 0.0))

    exit_price: Optional[float] = None
    exit_reason: Optional[str] = None
    notice_text: Optional[str] = None

    # 1. Check Exit Conditions against current active TP / SL first
    if high_p >= tp:
        exit_price = tp
        exit_reason = "TP"
    elif low_p <= sl:
        exit_price = sl
        exit_reason = "TRAILING_TP" if active.get("trailing_locked", False) else "SL"
    elif signal_action == "SELL" and current_price > entry_p + SPREAD_THB + 50.0:
        exit_price = float(current_price)
        exit_reason = "SELL_SIGNAL"
    elif trail_trig > 0 and high_p >= trail_trig and not active.get("trailing_locked", False):
        # Activate Trailing Profit Lock for subsequent bars
        if trail_lock > sl:
            active["sl"] = trail_lock
            active["trailing_locked"] = True
            _save_stats(data)
            notice_text = (
                f"🔒 *อัปเดตรอบที่ #{active['round_id']} (ล็อกกำไรอัตโนมัติ)*\n"
                f"• ราคาทองพุ่งแตะ `{high_p:,.0f}` บ. แล้ว!\n"
                f"• ระบบเลื่อนจุดล็อกกำไรขั้นต่ำขึ้นมาที่ `{trail_lock:,.0f}` บ. "
                f"(ล็อกบวกขั้นต่ำ `+{trail_lock - entry_p - SPREAD_THB:,.0f}` บ. สุทธิ)"
            )

    if exit_price is not None and exit_reason is not None:
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        gross = round(exit_price - entry_p, 2)
        net = round(gross - SPREAD_THB, 2)
        closed = {
            "round_id": active["round_id"],
            "setup_name": active.get("setup_name", ""),
            "confidence": active.get("confidence", ""),
            "entry_time": active["entry_time"],
            "entry_price": entry_p,
            "exit_time": now_str,
            "exit_price": round(exit_price, 2),
            "exit_reason": exit_reason,
            "gross_pnl": gross,
            "spread_cost": SPREAD_THB,
            "net_pnl": net,
            "result": "WIN" if net > 0 else "LOSS",
        }
        data["active_round"] = None
        data["completed_rounds"].append(closed)
        _save_stats(data)
        _append_round_csv(closed)

        reason_label = {
            "TP": "🎯 ชนเป้าทำกำไร (TP)",
            "TRAILING_TP": "🔒 ปิดที่จุดล็อกกำไร (Trailing Lock)",
            "SELL_SIGNAL": "🔴 สัญญาณขายทำกำไร (Overbought SELL)",
            "SL": "🛑 ตัดขาดทุน (Stop Loss)",
        }.get(exit_reason, exit_reason)
        icon = "🎉 กำไร" if net > 0 else "🔻 ขาดทุน"

        summary_block = format_signal_stats_message(current_price=current_price)
        closed_msg = (
            f"🏁 *จบการเทรดรอบที่ #{closed['round_id']} (นับรอบอัตโนมัติ)*\n"
            f"• รูปแบบสัญญาณ: `{closed['setup_name']}`\n"
            f"• จุดแจ้งซื้อ: `{closed['entry_price']:,.0f}` บ. ({closed['entry_time']})\n"
            f"• จุดปิดขาย: `{closed['exit_price']:,.0f}` บ. ({reason_label})\n"
            f"• *ผลลัพธ์รอบนี้:* {icon} `{net:+,.0f}` บาท/บาททอง (ก่อนหัก Spread `{gross:+,.0f}` บ.)\n\n"
            f"────────────────────\n"
            f"{summary_block}"
        )
        return closed, closed_msg

    return None, notice_text


def compute_signal_stats() -> dict:
    """Compute cumulative statistics across all auto-tracked BUY-to-SELL rounds."""
    data = _load_stats()
    rounds = data.get("completed_rounds", [])
    active = data.get("active_round")

    total = len(rounds)
    wins = [r for r in rounds if r["net_pnl"] > 0]
    losses = [r for r in rounds if r["net_pnl"] <= 0]
    win_rate = (len(wins) / total * 100.0) if total > 0 else 0.0
    total_gross = sum(r["gross_pnl"] for r in rounds)
    total_net = sum(r["net_pnl"] for r in rounds)
    gross_win = sum(r["net_pnl"] for r in wins)
    gross_loss = abs(sum(r["net_pnl"] for r in losses))
    pf = (gross_win / gross_loss) if gross_loss > 0 else (float("inf") if gross_win > 0 else 0.0)

    return {
        "total_rounds": total,
        "wins": len(wins),
        "losses": len(losses),
        "win_rate_pct": round(win_rate, 2),
        "total_gross_pnl": round(total_gross, 2),
        "total_net_pnl": round(total_net, 2),
        "avg_net_pnl": round(total_net / total, 2) if total > 0 else 0.0,
        "profit_factor": round(pf, 2) if pf != float("inf") else "INF",
        "active_round": active,
        "recent_rounds": rounds[-5:],
    }


def format_signal_stats_message(current_price: Optional[float] = None) -> str:
    """Format the Bot Auto-Round Statistics (BUY -> SELL) for Telegram."""
    s = compute_signal_stats()
    lines = [
        "📈 *โหมดสถิติบอท (นับ 1 รอบอัตโนมัติ: แจ้งซื้อ ➔ ขาย)*",
        f"• *จำนวนรอบทั้งหมด:* `{s['total_rounds']}` รอบ (ชนะ `{s['wins']}` / แพ้ `{s['losses']}`)",
        f"• *เปอร์เซ็นต์ชนะ (Win Rate):* `{s['win_rate_pct']:.2f}%`",
        f"• *ยอดบวกลบสะสมสุทธิ (หัก Spread {SPREAD_THB:.0f} บ.):* `{s['total_net_pnl']:+,.0f}` บาท/บาททอง",
        f"• ยอดบวกลบก่อนหัก Spread: `{s['total_gross_pnl']:+,.0f}` บาท",
        f"• เฉลี่ยต่อรอบ: `{s['avg_net_pnl']:+,.0f}` บ. | Profit Factor: `{s['profit_factor']}`",
    ]

    active = s["active_round"]
    if active:
        unreal_str = ""
        if current_price is not None:
            unreal_net = (current_price - active["entry_price"]) - SPREAD_THB
            unreal_str = f" | ลอยตัวตอนนี้: `{unreal_net:+,.0f}` บ."
        lock_tag = " 🔒ล็อกกำไรแล้ว" if active.get("trailing_locked") else ""
        lines.append(
            f"\n⏳ *รอบที่กำลังเปิดอยู่ (รอบที่ #{active['round_id']}):*\n"
            f"  • แจ้งซื้อ @ `{active['entry_price']:,.0f}` บ. ({active['setup_name']}){unreal_str}\n"
            f"  • เป้า TP: `{active['tp']:,.0f}` บ. | จุด SL: `{active['sl']:,.0f}` บ.{lock_tag}"
        )
    else:
        lines.append("\n⏳ *รอบที่กำลังเปิดอยู่:* รอสัญญาณเข้าซื้อรอบถัดไป")

    if s["recent_rounds"]:
        lines.append("\n📝 *5 รอบล่าสุดที่จบแล้ว:*")
        for r in reversed(s["recent_rounds"]):
            icon = "✅" if r["net_pnl"] > 0 else "❌"
            lines.append(
                f"  {icon} รอบ #{r['round_id']}: `{r['entry_price']:,.0f}` ➔ `{r['exit_price']:,.0f}` "
                f"({r['exit_reason']}) | `{r['net_pnl']:+,.0f}` บ."
            )

    return "\n".join(lines)
