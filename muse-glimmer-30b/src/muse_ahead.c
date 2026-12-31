/* Reading ahead: the drafter guesses the next tokens, and the big model reads them together with the last
 * token of the text. That takes much less time than one after the other. Then muse_engine_next compares
 * each guess with what the big model would write, and muse_engine_read has nothing to do for the right ones.
 *
 * Nothing has to be undone for a wrong guess. Its keys and values are behind the end of the text, where
 * nobody looks, and the next tokens overwrite them. */
#include "muse_engine_int.h"

int muse_read_ahead(muse_engine *e, int32_t token) {
    e->picked = false;
    const uint32_t k = e->pos - 1 - e->out_pos;
    if (k < e->n_ahead && e->draft[k].id == token) { /* it has been read already */
        e->pos++;
        e->n_accepted++;
        return 0;
    }
    uint32_t n = e->max_ctx - e->pos - 1;
    if (n > e->n_draft) n = e->n_draft;
    e->n_ahead = 0;
    e->n_out = 0; /* the drafter uses the same memory for its output */
    e->tokens[e->pos] = token;
    if (n) {
        const int guessed = token < 0 || (uint32_t)token >= e->gguf.n_vocab ? -1 : e->guess(e, token, n);
        if (guessed < 0) return -1;
        n = (uint32_t)guessed;
    }
    if (muse_forward(e, e->tokens + e->pos, n + 1, e->pos, n + 1) != 0) return -1;
    e->n_ahead = n;
    e->n_drafted += n;
    /* wrong guesses overwrite old tokens in the ring too */
    const uint32_t end = e->pos + n + 1;
    if (end > MUSE_RING && end - MUSE_RING > e->oldest) e->oldest = end - MUSE_RING;
    e->pos++;
    return 0;
}

/* If p gives d at least the chance that it was drawn with, it is taken. Else it is taken so often that its
 * chance becomes the one in p. The other times, the token is drawn from what the other tokens lack. */
int32_t muse_check_draft(muse_candidate *p, int n, const muse_candidate *q, int n_q, int32_t d, uint64_t *random) {
    float in_p = 0, in_q = 0, sum = 0;
    for (int i = 0; i < n; i++) if (p[i].id == d) in_p = p[i].chance;
    for (int i = 0; i < n_q; i++) if (q[i].id == d) in_q = q[i].chance;
    if (in_p > 0 && (in_p >= in_q || muse_random(random) * in_q < in_p)) return d;
    int left = 0;
    for (int i = 0; i < n; i++) {
        muse_candidate c = p[i];
        for (int j = 0; j < n_q; j++) if (q[j].id == c.id) c.chance -= q[j].chance;
        if (c.chance <= 0) continue;
        sum += c.chance;
        p[left++] = c;
    }
    if (left == 0) return p[0].id; /* only if p and q are the same but for rounding */
    for (int i = 0; i < left; i++) p[i].chance /= sum;
    return muse_pick(p, left, random);
}

int32_t muse_pick_ahead(muse_engine *e, muse_candidate *p, int n, uint64_t *random) {
    /* The guesses need random numbers of their own, that say nothing about the ones used here */
    if (!e->draft_random) {
        uint64_t x = *random + 0x9E3779B97F4A7C15u;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9u;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBu;
        e->draft_random = (x ^ (x >> 31)) | 1;
    }
    const uint32_t k = e->pos - 1 - e->out_pos;
    if (k >= e->n_ahead || e->draft[k].n == 0) return muse_pick(p, n, random);
    muse_draft *d = &e->draft[k];
    const int n_q = d->n;
    d->n = 0; /* a guess can be used only once: a second call must not depend on the first */
    return muse_check_draft(p, n, d->from, n_q, d->id, random);
}

void muse_engine_drafted(const muse_engine *e, uint64_t *drafted, uint64_t *accepted) {
    *drafted = e->n_drafted;
    *accepted = e->n_accepted;
}
