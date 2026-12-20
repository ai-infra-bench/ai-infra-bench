import sys
import xml.etree.ElementTree as ET

root = ET.parse(sys.argv[1]).getroot()
names = [case.attrib["name"] for case in root.findall(".//testcase")]
assert len(names) == int(sys.argv[2]), len(names)
assert len(names) == len(set(names)), names
assert not root.findall(".//failure")
assert not root.findall(".//error")
assert not root.findall(".//skipped")
