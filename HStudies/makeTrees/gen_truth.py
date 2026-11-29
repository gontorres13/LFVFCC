"""Ancestry and generator-record boson lookup for HStudies."""


def particle_key(part):
    """Stable-enough key for matching a particle returned through two podio handles."""
    try:
        oid = part.getObjectID()
        collection_id = getattr(oid, "collectionID", -1)
        return (int(collection_id), int(oid.index))
    except Exception:
        return None


def gen_daughters(p):
    return [d for d in p.getDaughters() if not d.isCreatedInSimulation()]


def terminal_bosons(mc_particles, pdg):
    return [p for p in mc_particles if p.getPDG() == pdg
            and not p.isCreatedInSimulation() and gen_daughters(p)
            and not any(d.getPDG() == pdg for d in gen_daughters(p))]


def is_h_mutau(h):
    ids = sorted(d.getPDG() for d in gen_daughters(h) if d.getPDG() != 22)
    return ids in ([-15, 13], [-13, 15])


def has_ancestor(part, ancestor):
    target = particle_key(ancestor)
    if target is None:
        return False
    seen = set()
    stack = list(part.getParents())
    while stack:
        p = stack.pop()
        key = particle_key(p)
        if key == target:
            return True
        if key is not None:
            if key in seen:
                continue
            seen.add(key)
        stack.extend(list(p.getParents()))
    return False


def find_zh(mc_particles):
    hs = terminal_bosons(mc_particles, 25)
    h = next((p for p in hs if is_h_mutau(p)), hs[0] if hs else None)
    zs = [z for z in terminal_bosons(mc_particles, 23)
          if not any(has_ancestor(z, h0) for h0 in hs)
          and not any(abs(d.getPDG()) == 25 for d in gen_daughters(z))]
    # Normally unique in ZH signal. For ambiguous records use highest E.
    z = max(zs, key=lambda p: p.getEnergy()) if zs else None
    return h, z, len(zs)


def origin(part, h, z):
    if h is not None and has_ancestor(part, h):
        return 25
    if z is not None and has_ancestor(part, z):
        return 23
    return 0
