import json
import pandas as pd


def encoded(value):
    if value is None or (not isinstance(value, (dict, list)) and pd.isna(value)):
        return "null"
    return json.dumps(value, default=str, ensure_ascii=False)


class Ledger:
    def __init__(self):
        self.issues, self.corrections, self.links = [], [], []
        self.dispositions = {}

    def log(self, source, row, rule, reason, action="retained", classification="uncertain",
            field=None, before=None, after=None, evidence=None, confidence=1.0,
            month=None, sku_id=None, region=None):
        issue_id = f"I{len(self.issues)+1:08d}"
        self.issues.append({"issue_id": issue_id, "source_file_id": source, "issue_type": rule,
                            "severity": "high" if action == "quarantined" else "info",
                            "month": month, "sku_id": sku_id, "region": region,
                            "classification": classification, "reason": reason, "action": action,
                            "rule_id": rule, "confidence": confidence, "evidence_json": encoded(evidence or {})})
        self.links.append({"issue_id": issue_id, "source_file_id": source, "source_row": int(row)})
        if field is not None:
            self.corrections.append({"correction_id": f"C{len(self.corrections)+1:08d}",
                                     "source_file_id": source, "source_row": int(row), "field_name": field,
                                     "before_json": encoded(before), "after_json": encoded(after),
                                     "rule_id": rule, "action": action, "confidence": confidence,
                                     "evidence_json": encoded(evidence or {})})
        key = (source, int(row))
        priority = {"retained": 0, "corrected": 1, "superseded": 2, "quarantined": 3}
        current = self.dispositions.get(key, "retained")
        if priority[action] > priority[current]:
            self.dispositions[key] = action

    def frames(self):
        return {"quality_issue": pd.DataFrame(self.issues, columns=["issue_id", "source_file_id", "issue_type", "severity", "month", "sku_id", "region", "classification", "reason", "action", "rule_id", "confidence", "evidence_json"]),
                "correction": pd.DataFrame(self.corrections, columns=["correction_id", "source_file_id", "source_row", "field_name", "before_json", "after_json", "rule_id", "action", "confidence", "evidence_json"]),
                "issue_record": pd.DataFrame(self.links, columns=["issue_id", "source_file_id", "source_row"])}
