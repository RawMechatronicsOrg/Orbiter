"""Static check of the lease gate against the contract.

Reads the route table in orbiter_main.c and the handlers in http_handlers.c and checks, for every route,
whether its handler passes through lease_denied() and how:
  ALWAYS  - the gate is the first statement of the handler
  COND    - the gate is behind the expected condition (only when switching on)
  NEVER   - the handler never calls the gate
Then compares that with the contract's lists. Exits 1 on any mismatch.
"""
import io
import re
import sys

import os

HERE = os.path.dirname(os.path.abspath(__file__))
MAIN = os.path.join(HERE, '..', 'orbiter_main.c')
HANDLERS = os.path.join(HERE, '..', 'http_handlers.c')

# The contract, verbatim.
NEEDS_HEADER = {
    '/move', '/spin', '/zero', '/calibrate', '/calibrate/el_sign', '/motor/calibrate',
    '/motor/compensation', '/test/jog', '/wifi', '/wifi/forget', '/ota', '/reboot',
}
CONDITIONAL = {                      # route -> the condition the gate must sit behind
    '/motors': 'en && lease_denied(req)',                       # enable only
    '/light':  'mode != LIGHT_OFF && lease_denied(req)',        # any mode but off
    '/laser':  'on && lease_denied(req)',                       # on only
}
ALWAYS_ALLOWED_POST = {
    '/stop', '/spin/stop', '/motor/calibrate/cancel', '/control/claim', '/control/release',
}

main = io.open(MAIN, encoding='utf-8').read()
src = io.open(HANDLERS, encoding='utf-8').read()

routes = re.findall(r'\{\s*\.uri\s*=\s*"([^"]+)",\s*\.method\s*=\s*(HTTP_\w+),\s*\.handler\s*=\s*(\w+)\s*\}', main)
assert routes, 'route table not found'


def body_of(handler):
    m = re.search(r'^esp_err_t %s\(httpd_req_t \*req\)\s*\{' % re.escape(handler), src, re.M)
    assert m, 'handler %s not found' % handler
    i, depth = m.end(), 1
    while depth:
        c = src[i]
        depth += (c == '{') - (c == '}')
        i += 1
    return src[m.end():i - 1]


def classify(handler):
    body = body_of(handler)
    calls = re.findall(r'[^\n]*lease_denied\(req\)[^\n]*', body)
    if not calls:
        return 'NEVER', None
    assert len(calls) == 1, '%s calls the gate %d times' % (handler, len(calls))
    first = body.strip().split('\n')[0].strip()
    if first == 'if (lease_denied(req)) return ESP_OK;':
        return 'ALWAYS', None
    m = re.search(r'if \((.*lease_denied\(req\))\) return ESP_OK;', calls[0])
    assert m, '%s: unexpected gate line: %s' % (handler, calls[0].strip())
    return 'COND', m.group(1)


errors = []
seen = set()
print('%-26s %-13s %-34s %s' % ('route', 'method', 'handler', 'gate'))
for uri, method, handler in routes:
    if method == 'HTTP_OPTIONS':
        if handler != 'handler_options':
            errors.append('%s OPTIONS is not the CORS handler' % uri)
        continue
    kind, cond = classify(handler)
    print('%-26s %-13s %-34s %s%s' % (uri, method, handler, kind, ' [' + cond + ']' if cond else ''))
    seen.add(uri)
    if method == 'HTTP_GET':
        want = 'NEVER'
    elif uri in NEEDS_HEADER:
        want = 'ALWAYS'
    elif uri in CONDITIONAL:
        want = 'COND'
        if cond != CONDITIONAL[uri]:
            errors.append('%s: gate condition is "%s", expected "%s"' % (uri, cond, CONDITIONAL[uri]))
    elif uri in ALWAYS_ALLOWED_POST:
        want = 'NEVER'
    else:
        errors.append('%s %s is in neither list of the contract' % (method, uri))
        continue
    if kind != want:
        errors.append('%s %s: gate is %s, contract says %s' % (method, uri, kind, want))

for uri in (NEEDS_HEADER | set(CONDITIONAL) | ALWAYS_ALLOWED_POST) - seen:
    errors.append('%s is in the contract but has no route' % uri)

# The conditional handlers must check the lease BEFORE acting.
for handler, act in (('handler_motors', 'motion_set_motors(en)'), ('handler_light', 'lights_set_mode(mode)'),
                     ('handler_laser', 'lights_set_laser(on)')):
    b = body_of(handler)
    if b.index('lease_denied(req)') > b.index(act):
        errors.append('%s acts before it checks the lease' % handler)

# The stop handler must not be able to refuse.
for handler in ('handler_stop', 'handler_spin_stop', 'handler_motor_calibrate_cancel', 'handler_options'):
    if 'lease_denied' in body_of(handler):
        errors.append('%s can be refused by the lease' % handler)

# CORS lets a browser send the owner header.
if not re.search(r'"Access-Control-Allow-Headers",\s*"Content-Type, " OWNER_HEADER', src) or \
        '#define OWNER_HEADER "X-Orbiter-Owner"' not in src:
    errors.append('X-Orbiter-Owner is not in the CORS allowed headers')

n_routes = len(routes)
print()
print('%d routes in the table (+ /ws/log)' % n_routes)
if errors:
    print('MISMATCH:')
    for e in errors:
        print('  -', e)
    sys.exit(1)
print('route policy matches the contract')
