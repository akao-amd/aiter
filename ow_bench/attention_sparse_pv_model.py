"""BRIEF v1 + Amendment1: independent sparse-PV coordinates and inventory.

Finite products and address proofs only; no GPU or energy claim.
"""


def inventory(bounded):
    rows = [
        dict(case=case, row=13, token=49, seed=0, stride=stride)
        for stride in (256, 512)
        for case in ("zero", "basis")
    ]
    if not bounded:
        rows += [
            dict(case="basis", row=row, token=token, seed=0, stride=256)
            for row in range(16)
            for token in range(64)
        ]
        rows += [
            dict(case="coded", row=13, token=49, seed=seed, stride=stride)
            for stride in (128, 256, 512)
            for seed in range(6)
        ]
        rows += [
            dict(case="content_replay", row=13, token=49, seed=seed, stride=stride)
            for stride in (128, 256, 512)
            for seed in (0, 3, 1)
        ]
    assert len(rows) == (4 if bounded else 1055)
    return rows


def coordinates():
    """Independently prove the selected product and each packed byte."""
    p_checks = b_checks = out_checks = products = load_checks = 0
    for lane in range(32):
        row, half = (lane % 16, lane // 16)
        for e in range(32):
            token = e % 8 + half * 8 + e // 8 * 16
            matrix_offset = (e // 8 * 8 + e % 8) * 32 + half * 16 + row
            assert matrix_offset == e * 32 + lane
            compressed_group, selected = (token // 2, token % 2)
            reduction = compressed_group * 4 + row // 8 * 2 + selected
            assert 2 * (reduction // 4) + reduction % 2 == token
            assert reduction // 2 % 2 == row // 8
            p_checks += 1
        for tile in range(4):
            for e in range(64):
                reduction = e % 16 + half * 16 + e // 16 * 32
                token = 2 * (reduction // 4) + reduction % 2
                head = reduction // 2 % 2
                dim = tile * 16 + row
                register_offset = (
                    (reduction // 32 * 16 + reduction % 16) * 32
                    + reduction // 16 % 2 * 16
                    + row
                )
                assert register_offset == e * 32 + lane
                assert 0 <= token < 64 and head in (0, 1) and (0 <= dim < 64)
                b_checks += 1
            for register in range(8):
                output_row = half * 8 + register
                output_dim = tile * 16 + row
                assert 0 <= output_row < 16 and 0 <= output_dim < 64
                out_checks += 1
    assert (p_checks, b_checks, out_checks) == (1024, 8192, 1024)
    for stride in (128, 256, 512):
        addresses = []
        for reduction in range(128):
            token = 2 * (reduction // 4) + reduction % 2
            head = reduction // 2 % 2
            addresses += [token * stride + head * 64 + dim for dim in range(64)]
        plain = [token * stride + dim for token in range(64) for dim in range(128)]
        assert sorted(addresses) == plain
        assert len(set(addresses)) == 8192 and max(addresses) < 64 * stride
        owned = []
        for tile in range(4):
            for lane in range(32):
                for register in range(16):
                    reduction = lane // 4 + 8 * register
                    token = 2 * (reduction // 4) + reduction % 2
                    head = reduction // 2 % 2
                    for byte in range(4):
                        dim = tile * 16 + lane % 4 * 4 + byte
                        owned.append(token * stride + head * 64 + dim)
                        load_checks += 1
        assert len(owned) == len(set(owned)) == 8192
        assert sorted(owned) == plain
    for seed in (0, 1, 5, 19):
        probability = [
            [(row * 5 + token * 3 + seed) % 4 for token in range(64)]
            for row in range(16)
        ]
        value = [
            [(token * 3 + dim * 7 + seed) % 5 - 2 for dim in range(128)]
            for token in range(64)
        ]
        for row in range(16):
            for dim in range(64):
                dense = sum(
                    (
                        probability[row][token] * value[token][row // 8 * 64 + dim]
                        for token in range(64)
                    )
                )
                sparse = 0
                for reduction in range(128):
                    token = 2 * (reduction // 4) + reduction % 2
                    head = reduction // 2 % 2
                    if head == row // 8:
                        sparse += (
                            probability[row][token] * value[token][head * 64 + dim]
                        )
                assert dense == sparse
                products += 1
    return dict(
        probability_bytes=p_checks,
        value_bytes=b_checks,
        value_load_byte_ownership_checks=load_checks,
        output_coordinates=out_checks,
        finite_integer_products=products,
        address_strides=[128, 256, 512],
        requested_v_bytes=8192,
        probability_packing="compressed token order, head-specific selectors 0/1 or 2/3",
        value_mapping="token=2*(c//4)+c%2, head=(c//2)%2",
        status="CPU_COORDINATES_AND_FINITE_PRODUCTS_PASS",
        native_value_semantics_proven=False,
    )
