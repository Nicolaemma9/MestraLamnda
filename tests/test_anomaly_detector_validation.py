import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest import mock

from streaming import anomaly_detector


class ValidateECGMessageTests(unittest.TestCase):
    def setUp(self):
        self.valid_message = {
            "patient_id": "PACIENTE-100",
            "ecg_value": 0.125,
            "timestamp": "2026-12-05T10:30:00",
        }

    def test_accepts_simulator_message_format(self):
        self.assertEqual(anomaly_detector.validate_ecg_message(self.valid_message), (True, None))

    def test_rejects_missing_required_fields(self):
        for field in ("patient_id", "ecg_value", "timestamp"):
            with self.subTest(field=field):
                message = dict(self.valid_message)
                del message[field]
                valid, reason = anomaly_detector.validate_ecg_message(message)
                self.assertFalse(valid)
                self.assertIn(field, reason)

    def test_rejects_non_numeric_ecg_value(self):
        message = dict(self.valid_message, ecg_value="no-numérico")
        valid, reason = anomaly_detector.validate_ecg_message(message)
        self.assertFalse(valid)
        self.assertIn("numérico", reason)

    def test_rejects_non_finite_ecg_values(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                message = dict(self.valid_message, ecg_value=value)
                valid, reason = anomaly_detector.validate_ecg_message(message)
                self.assertFalse(valid)
                self.assertIn("finito", reason)

    def test_rejects_invalid_patient_and_timestamp_types(self):
        for field, value in (("patient_id", 100), ("timestamp", None)):
            with self.subTest(field=field):
                message = dict(self.valid_message, **{field: value})
                valid, reason = anomaly_detector.validate_ecg_message(message)
                self.assertFalse(valid)
                self.assertIn(field, reason)

    def test_invalid_message_does_not_stop_following_valid_message(self):
        invalid_message = dict(self.valid_message)
        del invalid_message["patient_id"]
        valid_event = SimpleNamespace(value=self.valid_message)
        invalid_event = SimpleNamespace(value=invalid_message)

        class FakeModel:
            def predict(self, input_data):
                return [1]

        class FakeDatabase:
            instances = []

            def __init__(self, config):
                self.saved = []
                self.closed = False
                self.__class__.instances.append(self)

            def init_table(self):
                pass

            def save_anomaly(self, patient_id, timestamp, ecg_value, is_anomaly):
                self.saved.append((patient_id, timestamp, ecg_value, is_anomaly))

            def close(self):
                self.closed = True

        FakeDatabase.instances.clear()
        output = io.StringIO()
        with mock.patch.object(anomaly_detector, "load_latest_model", return_value=FakeModel()), \
                mock.patch.object(anomaly_detector, "DatabaseManager", FakeDatabase), \
                mock.patch.object(anomaly_detector, "KafkaConsumer", return_value=[invalid_event, valid_event]), \
                mock.patch.object(anomaly_detector, "WINDOW_SIZE", 1), \
                contextlib.redirect_stdout(output):
            anomaly_detector.run_anomaly_detector()

        self.assertIn("Mensaje ECG rechazado", output.getvalue())
        self.assertEqual(len(FakeDatabase.instances), 1)
        self.assertEqual(
            FakeDatabase.instances[0].saved,
            [("PACIENTE-100", "2026-12-05T10:30:00", 0.125, False)],
        )
        self.assertTrue(FakeDatabase.instances[0].closed)


if __name__ == "__main__":
    unittest.main()
