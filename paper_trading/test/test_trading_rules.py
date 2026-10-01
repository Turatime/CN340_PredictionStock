# บันทึกเป็น test_trading_rules.py แล้วรัน: python test_trading_rules.py
from trading_rules import (
    calculate_round_trip_cost_pct,
    calculate_effective_hurdle,
    select_target_position,
)

def test_rules():
    # 1. ADVANC (ราคา 270 บาท, Tick 1.00 บาท)
    adv_cost = calculate_round_trip_cost_pct("ADVANC", 270.0)
    adv_hurdle = calculate_effective_hurdle("ADVANC", 270.0, base_hurdle_pct=0.20)
    print(f"ADVANC Round-trip Cost: {adv_cost:.4f}% | Effective Hurdle: {adv_hurdle:.4f}%")
    assert adv_hurdle > adv_cost, "Hurdle must cover trading cost + 0.10pp"

    # 2. KBANK (ราคา 150 บาท, Tick 0.50 บาท)
    kbank_cost = calculate_round_trip_cost_pct("KBANK", 150.0)
    kbank_hurdle = calculate_effective_hurdle("KBANK", 150.0, base_hurdle_pct=0.10)
    print(f"KBANK Round-trip Cost:  {kbank_cost:.4f}% | Effective Hurdle: {kbank_hurdle:.4f}%")

    # 3. ทดสอบ ploy-v2 Sizing
    # กรณีไม่ผ่าน Hurdle -> ต้องได้ 0.0
    pos_fail = select_target_position("ploy-v2", pred_return_pct=0.3, proba_up=0.62, ticker="ADVANC", close_price=270.0)
    assert pos_fail == 0.0, "Should be 0.0 when failing T1 hurdle"

    # กรณีผ่าน Hurdle และ proba_up = 0.56 -> (0.56 - 0.50) / 0.15 = 0.40
    pos_partial = select_target_position("ploy-v2", pred_return_pct=1.2, proba_up=0.56, ticker="ADVANC", close_price=270.0)
    assert abs(pos_partial - 0.40) < 1e-4, f"Expected 0.40, got {pos_partial}"

    # กรณีผ่าน Hurdle และ proba_up >= 0.65 -> ต้อง clip ที่ 1.0
    pos_full = select_target_position("ploy-v2", pred_return_pct=1.2, proba_up=0.70, ticker="ADVANC", close_price=270.0)
    assert pos_full == 1.0, f"Expected 1.0, got {pos_full}"

    print("[PASSED] All trading rule checks passed successfully!")

if __name__ == "__main__":
    test_rules()