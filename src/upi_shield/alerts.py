"""Customer alerts in English, Hindi and Telugu.

Each reason group from the model becomes a plain-language sentence, so a
customer (or bank analyst) sees *why* a payment was stopped.
"""
from __future__ import annotations

HEADERS = {
    "BLOCK": {
        "en": "Payment blocked to protect you",
        "hi": "आपकी सुरक्षा के लिए भुगतान रोका गया",
        "te": "మీ భద్రత కోసం చెల్లింపు నిలిపివేయబడింది",
    },
    "STEP_UP": {
        "en": "Please verify this payment",
        "hi": "कृपया इस भुगतान की पुष्टि करें",
        "te": "దయచేసి ఈ చెల్లింపును నిర్ధారించండి",
    },
    "APPROVE": {
        "en": "Payment approved",
        "hi": "भुगतान स्वीकृत",
        "te": "చెల్లింపు ఆమోదించబడింది",
    },
}

ADVICE = {
    "en": "Never share your UPI PIN or OTP. You never need a PIN to receive money.",
    "hi": "अपना UPI PIN या OTP कभी साझा न करें। पैसे पाने के लिए PIN की ज़रूरत नहीं होती।",
    "te": "మీ UPI PIN లేదా OTP ఎవరితోనూ పంచుకోకండి. డబ్బు అందుకోవడానికి PIN అవసరం లేదు.",
}

REASONS = {
    "new_device": {
        "en": "Payment from a new device never used on this account",
        "hi": "नए डिवाइस से भुगतान, जो इस खाते पर पहले कभी इस्तेमाल नहीं हुआ",
        "te": "ఈ ఖాతాలో ఇంతకు ముందు వాడని కొత్త డివైస్ నుండి చెల్లింపు",
    },
    "location": {
        "en": "Location is {dist:,.0f} km from your usual city",
        "hi": "स्थान आपके सामान्य शहर से {dist:,.0f} किमी दूर है",
        "te": "ప్రదేశం మీ సాధారణ నగరం నుండి {dist:,.0f} కి.మీ. దూరంలో ఉంది",
    },
    "amount": {
        "en": "Amount ₹{amount:,.0f} is {ratio:.1f}x your usual payment",
        "hi": "राशि ₹{amount:,.0f} आपके सामान्य भुगतान से {ratio:.1f} गुना है",
        "te": "మొత్తం ₹{amount:,.0f} మీ సాధారణ చెల్లింపుకు {ratio:.1f} రెట్లు",
    },
    "timing": {
        "en": "Unusual time for you ({hour:02d}:{minute:02d})",
        "hi": "आपके लिए असामान्य समय ({hour:02d}:{minute:02d})",
        "te": "మీకు అసాధారణ సమయం ({hour:02d}:{minute:02d})",
    },
    "new_payee": {
        "en": "First payment to this UPI ID",
        "hi": "इस UPI ID को पहली बार भुगतान",
        "te": "ఈ UPI IDకి మొదటిసారి చెల్లింపు",
    },
    "receiver_age": {
        "en": "Receiver's UPI ID is only {age:.0f} days old",
        "hi": "प्राप्तकर्ता की UPI ID केवल {age:.0f} दिन पुरानी है",
        "te": "స్వీకర్త UPI ID కేవలం {age:.0f} రోజుల పాతది",
    },
    "mule_receiver": {
        "en": "Receiver got money from {fanin:.0f} different people in 24 hours (possible mule account)",
        "hi": "प्राप्तकर्ता को 24 घंटे में {fanin:.0f} अलग-अलग लोगों से पैसे मिले (संदिग्ध म्यूल खाता)",
        "te": "స్వీకర్తకు 24 గంటల్లో {fanin:.0f} మంది నుండి డబ్బు వచ్చింది (అనుమానాస్పద మ్యూల్ ఖాతా)",
    },
    "velocity": {
        "en": "{count:.0f} payments from your account in the last hour",
        "hi": "पिछले 1 घंटे में आपके खाते से {count:.0f} भुगतान",
        "te": "గత 1 గంటలో మీ ఖాతా నుండి {count:.0f} చెల్లింపులు",
    },
    "pin": {
        "en": "{pin:.0f} wrong PIN attempt(s) before this payment",
        "hi": "इस भुगतान से पहले {pin:.0f} बार गलत PIN डाला गया",
        "te": "ఈ చెల్లింపుకు ముందు {pin:.0f} సార్లు తప్పు PIN నమోదు చేశారు",
    },
    "collect": {
        "en": "This is a collect request: you are SENDING money, not receiving it",
        "hi": "यह कलेक्ट रिक्वेस्ट है: आप पैसे भेज रहे हैं, पा नहीं रहे",
        "te": "ఇది కలెక్ట్ రిక్వెస్ట్: మీరు డబ్బు పంపుతున్నారు, అందుకోవడం లేదు",
    },
    "qr": {
        "en": "QR payment to an unverified merchant",
        "hi": "अनजान व्यापारी को QR भुगतान",
        "te": "ధృవీకరించని వ్యాపారికి QR చెల్లింపు",
    },
}


def reason_key(group: str, f: dict) -> str | None:
    """Map a model reason group to a message key, only if the value is actually unusual."""
    if group == "txn_type":
        if f["type_collect"]:
            return "collect"
        if f["type_qr"]:
            return "qr"
        return None
    if group == "new_device":
        return "new_device" if f["is_new_device"] else None
    if group == "new_payee":
        return "new_payee" if f["is_new_payee"] else None
    if group == "location":
        return "location" if f["dist_from_home_km"] >= 50 else None
    if group == "amount":
        return "amount" if f["amount_to_avg"] >= 1.5 else None
    if group == "timing":
        return "timing"
    if group == "receiver_age":
        return "receiver_age" if f["receiver_age_days"] < 180 else None
    if group == "mule_receiver":
        return "mule_receiver" if f["receiver_fanin_24h"] >= 2 and not f["receiver_is_merchant"] else None
    if group == "velocity":
        return "velocity" if f["txn_count_1h"] >= 1 else None
    if group == "pin":
        return "pin" if f["pin_attempts"] >= 1 else None
    return None


def render(key: str, f: dict, lang: str) -> str:
    hour = int(f["hour"])
    values = dict(
        dist=f["dist_from_home_km"], amount=f["amount"], ratio=f["amount_to_avg"],
        hour=hour, minute=int(round((f["hour"] - hour) * 60)) % 60, age=f["receiver_age_days"],
        fanin=f["receiver_fanin_24h"], count=f["txn_count_1h"] + 1, pin=f["pin_attempts"],
    )
    return REASONS[key][lang].format(**values)


def build_alert(decision: str, reason_keys: list[str], f: dict) -> dict:
    out = {}
    for lang in ("en", "hi", "te"):
        lines = [HEADERS[decision][lang]]
        lines += [f"• {render(k, f, lang)}" for k in reason_keys]
        if decision != "APPROVE":
            lines.append(ADVICE[lang])
        out[lang] = "\n".join(lines)
    return out
