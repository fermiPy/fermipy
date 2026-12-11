#!/usr/bin/env python
"""Print the docs/changelog.rst section of a version as GitHub markdown.

Used by the deploy workflow to write the notes of the GitHub Release
created for a version tag.

Usage: python .github/scripts/changelog_section.py VERSION [CHANGELOG]

VERSION may have a leading 'v' and trailing '.0' components (1.2.0 also
matches a "1.2 (...)" heading).  Exits with status 1 if no section is
found.
"""
import re
import sys

CHANGELOG_URL = 'https://fermipy.readthedocs.io/en/latest/changelog.html'


def version_keys(version):
    """Return the heading versions that match a tag, e.g. 1.2.0 -> 1.2.0, 1.2"""
    version = version.lstrip('v')
    keys = [version]
    while keys[-1].endswith('.0') and keys[-1].count('.') > 1:
        keys.append(keys[-1][:-2])
    return keys


def find_section(lines, version):
    """Return the release date and the body lines of the section of the
    given version."""
    keys = version_keys(version)
    is_heading = lambda i: (i + 1 < len(lines) and lines[i].strip() and
                            re.match(r'^-{3,}\s*$', lines[i + 1]))
    start, date = None, None
    for i in range(len(lines)):
        if not is_heading(i):
            continue
        if start is not None:
            return date, lines[start:i]
        title = lines[i].split('(')[0].strip()
        if title in keys:
            start = i + 2
            m = re.search(r'\((.*?)\)', lines[i])
            date = m.group(1) if m else None
    return (date, lines[start:]) if start is not None else (None, None)


def rst_to_markdown(text):
    """Convert the reST markup used in the changelog to markdown."""
    # `text <url>`_ -> [text](url)
    text = re.sub(r'`([^`<]+?)\s*<([^>]+)>`_+', r'[\1](\2)', text)
    # ``code`` -> `code`
    text = re.sub(r'``(.+?)``', r'`\1`', text)
    # `~fermipy.module.Class.method` -> `Class.method`
    text = re.sub(r'`~?((?:[\w]+\.)*)([\w]+\.[\w]+)`',
                  lambda m: '`%s`' % m.group(2), text)
    return text


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    version = sys.argv[1]
    path = sys.argv[2] if len(sys.argv) > 2 else 'docs/changelog.rst'
    with open(path) as f:
        lines = f.read().splitlines()

    date, body = find_section(lines, version)
    if body is None or not ''.join(body).strip():
        sys.stderr.write('No changelog section found for %s\n' % version)
        sys.exit(1)

    if date:
        print('Released on %s.\n' % date)
    print(rst_to_markdown('\n'.join(body).strip()))
    print('\nSee the full [changelog](%s).' % CHANGELOG_URL)


if __name__ == '__main__':
    main()
