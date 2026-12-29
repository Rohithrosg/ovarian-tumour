from src.web_serial import message_html, web_serial_html


def test_message_element_has_exact_protocol_line():
    html = message_html("HIGH", 0.9123, 0.03, 4)
    assert 'id="ov-msg"' in html and 'data-msg="HIGH,0.912,0.030"' in html   # LABEL,p,s, 3 decimals
    assert 'data-run="4:HIGH,0.912,0.030"' in html


def test_a_new_run_id_changes_the_marker():
    assert message_html("LOW", 0.1, 0.0, 1) != message_html("LOW", 0.1, 0.0, 2)
    assert message_html("LOW", 0.1, 0.0, None)                                 # None run id is safe


def test_page_is_constant_keeps_port_open_and_has_disclaimer():
    page = web_serial_html()
    assert page == web_serial_html()                      # same text every run, so the page is not reloaded
    assert "115200" in page and "STATE," in page and "setInterval" in page
    assert "port.close" not in page                       # closing the port restarts the ESP32
    assert "Research prototype. Not a medical diagnosis." in page
