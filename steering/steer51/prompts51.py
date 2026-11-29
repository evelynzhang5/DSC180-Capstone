"""Study 3 section D: fresh scene splits for the predictor experiment (written Nov 29, 2026, before any generation).

Rules (README D1):
- no subject noun and no background phrase shared with prompts48.DEV / prompts48.CONFIRM;
- no noun or background shared between the three splits;
- every prompt follows the prompts48 pattern (one clear subject, a textured background, same suffix).

The 10 eligible dev scenes are regression checks only; they never select or decide anything.
"""
SUFFIX = ", highly detailed background"

TRAIN = [   # predictor training only; seeds 301-336 and 351-386
    ("a red fox sitting on a rock, a canyon with layered red cliffs behind it", "fox"),
    ("a white rabbit on a stone step, a temple courtyard with lanterns behind it", "rabbit"),
    ("a green parrot on a perch, a tropical aquarium with fish tanks behind it", "parrot"),
    ("a tortoise on sand, desert dunes and dry shrubs behind it", "tortoise"),
    ("a mountain goat on a ledge, snowy peaks and glaciers behind it", "goat"),
    ("a deer standing in a clearing, autumn foliage in orange and red behind it", "deer"),
    ("a penguin on an ice floe, an icy bay with icebergs behind it", "penguin"),
    ("a tree frog on a leaf, a misty rainforest canopy behind it", "frog"),
    ("a duck on a wooden dock, a marina with cranes and containers behind it", "duck"),
    ("a squirrel on a railing, a botanical greenhouse full of ferns behind it", "squirrel"),
    ("a hedgehog on moss, a cave entrance with hanging vines behind it", "hedgehog"),
    ("a camel kneeling on gravel, a caravan of tents behind it", "camel"),
    ("a raccoon on a trash can, an alley with graffiti murals behind it", "raccoon"),
    ("a bald eagle on a post, a waterfall over mossy cliffs behind it", "eagle"),
    ("a lizard on a log, a rocky riverbed with rapids behind it", "lizard"),
    ("a swan on calm water, a palace with ornate columns behind it", "swan"),
    ("a red umbrella on a bench, a rainy train platform with commuters behind it", "umbrella"),
    ("a wooden chair on a porch rug, a vineyard with long rows of vines behind it", "chair"),
    ("an acoustic guitar on a stand, a concert stage with colourful lights behind it", "guitar"),
    ("a vintage camera on a table, a museum hall with framed paintings behind it", "camera"),
    ("a leather boot on a doorstep, a ski slope with skiers and lifts behind it", "boot"),
    ("a desk globe on a desk, an office floor with cubicles behind it", "globe"),
    ("a brass lantern on a ledge, castle ruins with crumbling arches behind it", "lantern"),
    ("a violin on a velvet cloth, an opera house balcony behind it", "violin"),
    ("a typewriter on a desk, a newsroom with cluttered desks behind it", "typewriter"),
    ("a skateboard on a ramp, a skate park with concrete bowls behind it", "skateboard"),
    ("a hiking backpack on a boulder, a rice terrace hillside behind it", "backpack"),
    ("an hourglass on a shelf, a workshop wall with hanging tools behind it", "hourglass"),
    ("a golden trophy on a pedestal, a gymnasium with bleachers behind it", "trophy"),
    ("a watermelon on a crate, a busy food court with tables behind it", "watermelon"),
    ("a chef in a white uniform, a restaurant kitchen line with steel counters behind them", "chef"),
    ("a firefighter in gear, a fire station with red engines behind them", "firefighter"),
    ("a violinist on a stage, an orchestra pit with music stands behind them", "violinist"),
    ("a hiker with trekking poles, a mountain pass with prayer flags behind them", "hiker"),
    ("a surfer holding a surfboard, crashing ocean waves and a pier behind them", "surfer"),
    ("a baker holding a tray of bread, a bakery display case behind them", "baker"),
]
SELECT = [  # model selection only (checkpoint / configuration choice); seeds 401-412
    ("a panda eating bamboo, a bamboo grove behind it", "panda"),
    ("a crab on wet rocks, a tide pool coastline behind it", "crab"),
    ("a butterfly on a stem, a lavender farm in purple rows behind it", "butterfly"),
    ("an elephant by a waterhole, an acacia savanna behind it", "elephant"),
    ("a robot toy on a carpet, a toy store with packed aisles behind it", "robot"),
    ("a pumpkin on hay, a harvest festival with stalls behind it", "pumpkin"),
    ("a basketball on a court, an indoor arena with scoreboards behind it", "basketball"),
    ("a telescope on a tripod, an observatory dome interior behind it", "telescope"),
    ("a nurse in scrubs, a hospital corridor with gurneys behind them", "nurse"),
    ("a mail carrier with a satchel, a suburban cul-de-sac with mailboxes behind them", "mail carrier"),
    ("a candle on a holder, a cathedral nave with stained glass behind it", "candle"),
    ("a bonsai in a pot, a zen rock garden with raked gravel behind it", "bonsai"),
]
TEST = [    # final predictor test only, run once; seeds 501-512
    ("a koala on a branch, a eucalyptus woodland behind it", "koala"),
    ("a flamingo in shallow water, a salt lake with mineral crusts behind it", "flamingo"),
    ("a snail on a stone, a mossy ravine with ferns and a creek behind it", "snail"),
    ("a meerkat standing on a mound, a dry scrubland with termite mounds behind it", "meerkat"),
    ("a cupcake on a plate, a candy shop with jars of sweets behind it", "cupcake"),
    ("a scooter parked on a sidewalk, a neon-lit night street with signs behind it", "scooter"),
    ("a snowman with a scarf, a frozen pond with ice skaters behind it", "snowman"),
    ("a wine bottle on a barrel, a wine cellar with stacked barrels behind it", "wine bottle"),
    ("a racing helmet on a bench, a race track paddock with pit garages behind it", "helmet"),
    ("an astronaut in a white suit, a rocket launch pad with gantries behind them", "astronaut"),
    ("a ballerina in a tutu, a rehearsal studio with mirrors and barres behind her", "ballerina"),
    ("a fisherman holding a rod, a misty fjord with steep rock walls behind him", "fisherman"),
]

CONFIRM_F3 = [  # F3 confirmation only (written Nov 29, 2026, before any F3 generation); seeds 601-636
    ("a peacock on a garden wall, a palace courtyard with fountains behind it", "peacock"),
    ("an otter on a riverbank, a willow-lined river with a stone bridge behind it", "otter"),
    ("a hummingbird at a feeder, a cottage garden with hollyhocks behind it", "hummingbird"),
    ("a llama on a mountain trail, terraced green hills behind it", "llama"),
    ("a seal on a pebble beach, a harbour with fishing boats behind it", "seal"),
    ("a chameleon on a branch, a jungle waterfall behind it", "chameleon"),
    ("a pelican on a pier post, a seaside boardwalk with shops behind it", "pelican"),
    ("a red panda on a tree limb, a rhododendron forest in bloom behind it", "red panda"),
    ("a toucan on a vine, a riverside village on stilts behind it", "toucan"),
    ("a beaver on a dam, a marshland with cattails behind it", "beaver"),
    ("a ladybug on a leaf, a vegetable plot with trellises behind it", "ladybug"),
    ("a goose on a farm path, a red barn and silos behind it", "goose"),
    ("a zebra at a fence, a safari lodge with thatched roofs behind it", "zebra"),
    ("a puffin on a cliff edge, sea stacks and crashing surf behind it", "puffin"),
    ("a brass compass on a map, a ship's cabin with wooden beams behind it", "compass"),
    ("a red kettle on a stove, a farmhouse kitchen with copper pots behind it", "kettle"),
    ("a vintage radio on a shelf, a record store with crowded bins behind it", "radio"),
    ("a teddy bear on a bed, a nursery with painted murals behind it", "teddy bear"),
    ("a model sailboat on a mantel, a library with tall ladders behind it", "sailboat"),
    ("a pair of roller skates on a rink, a roller disco with mirror balls behind it", "roller skates"),
    ("a pocket watch on an open book, an antique shop with cluttered cabinets behind it", "pocket watch"),
    ("a bowl of ramen on a counter, a noodle bar with steaming pots behind it", "ramen"),
    ("a volleyball on sand, a beach court with nets and umbrellas behind it", "volleyball"),
    ("a chess set on a table, a crowded chess club hall behind it", "chess set"),
    ("a birdhouse on a post, an orchard with apple trees behind it", "birdhouse"),
    ("a copper watering can on a step, a garden centre with racks of seedlings behind it", "watering can"),
    ("a ceramic vase on a plinth, an art gallery with sculptures behind it", "vase"),
    ("a tractor on a dirt road, a grain elevator and wheat fields behind it", "tractor"),
    ("a painter at an easel, a riverside promenade with cafes behind them", "painter"),
    ("a cyclist in a racing jersey, a mountain road with hairpin bends behind them", "cyclist"),
    ("a gardener holding a spade, a walled kitchen garden behind them", "gardener"),
    ("a drummer at a drum kit, a jazz club with dim lights behind them", "drummer"),
    ("a farmer in overalls, a cornfield with a scarecrow behind them", "farmer"),
    ("a pilot in a flight jacket, an airfield with parked planes behind them", "pilot"),
    ("a librarian holding books, a reading room with arched windows behind them", "librarian"),
    ("a beekeeper in a veil, rows of beehives and clover behind them", "beekeeper"),
]


def cases(split):
    """[(case_id, prompt, noun, seed)]."""
    if split == "train":
        out = [(f"t{i + 1:02d}a", p + SUFFIX, n, 301 + i) for i, (p, n) in enumerate(TRAIN)]
        out += [(f"t{i + 1:02d}b", p + SUFFIX, n, 351 + i) for i, (p, n) in enumerate(TRAIN)]
        return out
    src, base, tag = {"select": (SELECT, 401, "s"), "test": (TEST, 501, "x"), "f3": (CONFIRM_F3, 601, "f")}[split]
    return [(f"{tag}{i + 1:02d}", p + SUFFIX, n, base + i) for i, (p, n) in enumerate(src)]


def overlap_check():
    """Nouns must be unique across DEV, CONFIRM, TRAIN, SELECT, TEST (case-insensitive word match on the noun)."""
    import prompts48 as P48
    lists = dict(dev=P48.DEV, confirm=P48.CONFIRM, train=TRAIN, select=SELECT, test=TEST, f3=CONFIRM_F3)
    seen = {}
    bad = []
    for name, L in lists.items():
        for p, n in L:
            k = n.lower()
            if k in seen and seen[k] != name:
                bad.append((n, seen[k], name))
            seen[k] = name
    return bad
