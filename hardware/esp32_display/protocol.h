// Serial line parser for the result display. Pure C++ (no Arduino calls) so it can also be
// tested on a normal computer: see tests/test_firmware_protocol.py.
// Research prototype. Not a medical diagnosis.
//
// Request line (app -> device):  LABEL,p,s\n     LABEL in LOW | HIGH | DEFER, 0<=p<=1, 0<=s<=0.5
// Same rules and same error words as parse_request() in src/device.py.
#pragma once
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define PROTO_MAX_LINE 64

enum ProtoLabel { LBL_LOW = 0, LBL_HIGH = 1, LBL_DEFER = 2 };

struct ProtoRequest {
  int label;
  float p;
  float s;
};

// Trim spaces/tabs in place and return the new start.
static inline char* protoTrim(char* s) {
  while (*s == ' ' || *s == '\t') s++;
  char* e = s + strlen(s);
  while (e > s && (e[-1] == ' ' || e[-1] == '\t')) *--e = 0;
  return s;
}

static inline bool protoNumber(char* field, double* out) {
  field = protoTrim(field);
  if (*field == 0) return false;
  // plain decimal only: digits, sign, point, exponent (no hex, no inf, no nan)
  for (const char* c = field; *c; c++) {
    if (!((*c >= '0' && *c <= '9') || *c == '+' || *c == '-' || *c == '.' || *c == 'e' || *c == 'E'))
      return false;
  }
  char* end = 0;
  double v = strtod(field, &end);
  if (end == field || *end != 0 || !isfinite(v)) return false;
  *out = v;
  return true;
}

// `line` is the text WITHOUT the final '\n' (may end with '\r'), length n.
// Returns NULL when the line is valid, otherwise the error reason (sent back as "ERR,reason").
static inline const char* protoParse(const char* line, size_t n, ProtoRequest* out) {
  if (n > 0 && line[n - 1] == '\r') n--;
  if (n == 0 || n > PROTO_MAX_LINE) return "bad length";
  char buf[PROTO_MAX_LINE + 1];
  memcpy(buf, line, n);
  buf[n] = 0;
  char* f[3];
  int count = 0;
  char* start = buf;
  for (char* c = buf;; c++) {
    if (*c == ',' || *c == 0) {
      if (count >= 3) return "need 3 fields";
      f[count++] = start;
      if (*c == 0) break;
      *c = 0;
      start = c + 1;
    }
  }
  if (count != 3) return "need 3 fields";
  char* label = protoTrim(f[0]);
  int lab;
  if (strcmp(label, "LOW") == 0) lab = LBL_LOW;
  else if (strcmp(label, "HIGH") == 0) lab = LBL_HIGH;
  else if (strcmp(label, "DEFER") == 0) lab = LBL_DEFER;
  else return "bad label";
  double p, s;
  if (!protoNumber(f[1], &p) || !protoNumber(f[2], &s)) return "bad number";
  if (!(p >= 0.0 && p <= 1.0)) return "p out of range";
  if (!(s >= 0.0 && s <= 0.5)) return "s out of range";
  out->label = lab;
  out->p = (float)p;
  out->s = (float)s;
  return 0;
}
