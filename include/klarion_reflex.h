#ifndef KLARION_REFLEX_H
#define KLARION_REFLEX_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct KlarionReflexHandle KlarionReflexHandle;

typedef struct KlarionHeader {
    const char *name;
    size_t name_len;
    const char *value;
    size_t value_len;
} KlarionHeader;

typedef struct KlarionRequestC {
    const char *method;
    size_t method_len;
    const char *path;
    size_t path_len;
    const char *query;
    size_t query_len;
    uint8_t http_version;          /* 10, 11, 20, 30 */
    uint8_t has_verified_identity; /* 0 or 1 */
    uint32_t recent_burst_rpm;
    const KlarionHeader *headers;
    size_t headers_len;
    const uint8_t *body;
    size_t body_len;
} KlarionRequestC;

typedef enum KlarionTrafficClass {
    KLARION_TRAFFIC_HUMAN = 0,
    KLARION_TRAFFIC_BENIGN_BOT = 1,
    KLARION_TRAFFIC_AI_AGENT = 2,
    KLARION_TRAFFIC_CREDENTIAL_STUFFER = 3,
    KLARION_TRAFFIC_EXPLOIT_PROBE = 4
} KlarionTrafficClass;

typedef enum KlarionEnforcementAction {
    KLARION_ACTION_ALLOW = 0,
    KLARION_ACTION_CHALLENGE = 1,
    KLARION_ACTION_HONEYPOT = 2,
    KLARION_ACTION_BLOCK = 3
} KlarionEnforcementAction;

typedef struct KlarionWebVerdictC {
    uint8_t traffic_class;
    uint8_t action;
    uint8_t tier; /* 0 = Tier-0 Fast Reflex, 1 = Tier-1 Shared Trunk */
    uint8_t needs_escalation;
    float traffic_probs[5];
    float traffic_confidence;
    float traffic_margin;
    float threat_expected;
    uint8_t threat_level;
    float canary_prob;
    float step_up_prob;
    uint64_t ja4h_hash;
    uint32_t fast_flags;
} KlarionWebVerdictC;

KlarionReflexHandle *klarion_reflex_new_default(void);
KlarionReflexHandle *klarion_reflex_from_kref(const uint8_t *bytes, size_t len);
void klarion_reflex_free(KlarionReflexHandle *handle);

int32_t klarion_reflex_classify_web(
    const KlarionReflexHandle *handle,
    const KlarionRequestC *req,
    KlarionWebVerdictC *out);

int32_t klarion_reflex_classify_features(
    const KlarionReflexHandle *handle,
    const float *features_128,
    KlarionWebVerdictC *out);

const char *klarion_reflex_simd_backend(void);

#ifdef __cplusplus
}
#endif

#endif /* KLARION_REFLEX_H */
