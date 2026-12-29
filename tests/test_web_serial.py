from src.web_serial import web_serial_html


def test_page_has_exact_message_protocol_and_disclaimer():
    html = web_serial_html("HIGH", 0.9123, 0.03, 4)
    assert '"HIGH,0.912,0.030"' in html               # LABEL,p,s with 3 decimals
    assert "115200" in html and "STATE," in html
    assert "Research prototype. Not a medical diagnosis." in html


def test_label_is_json_escaped():
    assert '"LOW,0.100,0.000"' in web_serial_html("LOW", 0.1, 0.0, 1)
