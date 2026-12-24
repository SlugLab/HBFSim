#include "cluster.hpp"
#include <fstream>
#include <iostream>
using namespace hbfsim::pim;
using namespace hbfsim::pim::cluster;

static const char *usage =
    "hbfsim_pim_cluster ROUTES TIMING REQUESTS [key=value]...\n"
    "  mode=pool|own|gpu|ideal|overlap  dispatch=least|sticky spill\n"
    "  shape=trace|same|shift  hosts cohorts parts share cables cap stacks | eighths small gang unit\n"
    "  rate skip_s period_s seconds warm  constant steps jitter split\n"
    "  link rtt own_link own_rtt ops bw capacity fabric tr\n"
    "  hidden width k experts layers block  head\n";

struct Args {
  std::map<std::string, std::string> v{
      {"mode", "pool"},   {"dispatch", "least"},   {"shape", "trace"},
      {"hosts", "1"},     {"cohorts", "1"},        {"share", "1"},
      {"cap", "128"},     {"stacks", "1"},         {"eighths", "0"},
      {"small", "0"},     {"gang", "1"},           {"unit", "8"},
      {"rate", "1"},           {"skip_s", "0"},
      {"period_s", "0"},  {"seconds", "0"},        {"warm", "0"},
      {"constant", "0"},  {"steps", "0"},          {"jitter", "0"},
      {"split", "1"},     {"link", "85000000000"}, {"rtt", "10000"},
      {"own_link", "400000000000"},                {"own_rtt", "500"},
      {"ops", "1500000000000"},                    {"bw", "1152000000000"},
      {"capacity", "256000000000"},                {"fabric", "2000000000000"},
      {"hidden", "2048"}, {"width", "384"},        {"k", "8"},
      {"experts", "128"}, {"layers", "48"},        {"block", "64"},
      {"parts", "1"},       {"cables", "0"},
      {"spill", "0"},     {"tr", "4000"},     {"head", "1"}};
  template <class T> T parse(const std::string &key) const {
    const auto &s = v.at(key);
    T x{};
    auto [p, e] = std::from_chars(s.data(), s.data() + s.size(), x);
    need(e == std::errc() && p == s.data() + s.size(), key.c_str());
    return x;
  }
  U num(const std::string &key) const { return parse<U>(key); }
  double real(const std::string &key) const {
    double x = parse<double>(key);
    need(std::isfinite(x) && x >= 0 && x < 1e9, key.c_str());
    return x;
  }
  U pick(const std::string &key, std::vector<std::string> names) const {
    auto i = std::find(names.begin(), names.end(), v.at(key));
    need(i != names.end(), key.c_str());
    return U(i - names.begin());
  }
};
static std::ifstream open(const char *name) {
  std::ifstream in(name);
  need(bool(in), name);
  return in;
}

static int go(int argc, char **argv) {
  need(argc >= 4, usage);
  Args a;
  for (int i = 4; i < argc; ++i) {
    std::string s = argv[i];
    auto e = s.find('=');
    need(e != std::string::npos && a.v.contains(s.substr(0, e)), argv[i]);
    a.v[s.substr(0, e)] = s.substr(e + 1);
  }
  Options o;
  Config &c = o.pool;
  c.hidden = a.num("hidden");
  c.width = a.num("width");
  c.k = a.num("k");
  c.experts = a.num("experts");
  c.layers = a.num("layers");
  c.weight_block_bytes = a.num("block");
  c.stacks = a.num("stacks");
  c.ops = a.num("ops");
  c.bw = a.num("bw");
  c.capacity = a.num("capacity");
  c.link = a.num("link");
  c.rtt = a.num("rtt");
  c.fabric = a.num("fabric");
  c.tr = a.num("tr");
  auto rf = open(argv[1]), tf = open(argv[2]), qf = open(argv[3]);
  const Routes routes = read_routes(rf, c.layers, c.experts, c.k);
  const Timing timing = read_timing(tf);
  const auto trace = read_requests(qf);

  const U mode = a.pick("mode", {"gpu", "ideal", "pool", "own", "overlap"});
  if (mode == 4) {
    std::cout << "batch,drawn,recorded\n";
    for (U b = 1; b <= 128; b *= 2) {
      auto [drawn, recorded] = routes.overlap(b, 400);
      std::cout << b << ',' << drawn << ',' << recorded << '\n';
    }
    return 0;
  }
  o.mode = Mode(mode);
  o.shape = Shape(a.pick("shape", {"trace", "same", "shift"}));
  o.sticky = a.pick("dispatch", {"least", "sticky"});
  o.hosts = a.num("hosts");
  o.cohorts = a.num("cohorts");
  o.parts = a.num("parts");
  o.cables = a.pick("cables", {"0", "1"});
  o.spill = a.num("spill");
  o.share = a.num("share");
  o.cap = a.num("cap");
  o.split = a.pick("split", {"0", "1"});
  o.rate = a.real("rate");
  o.jitter = a.real("jitter");
  o.skip = U(a.real("skip_s") * 1e6);
  o.period = U(a.real("period_s") * 1e6);
  o.span = U(a.real("seconds") * 1e9);
  o.warm = U(a.real("warm") * 1e9);
  o.constant = a.num("constant");
  o.steps = a.num("steps");
  o.own_link = a.num("own_link");
  o.own_rtt = a.num("own_rtt");
  need(o.hosts <= 1024 && o.cohorts <= 16 && o.parts <= 16,
       "hosts, cohorts or parts");
  const U eighths = a.num("eighths");
  const bool small = a.pick("small", {"0", "1"});
  const Config full = c;
  const bool remote = o.mode == Mode::pool || o.mode == Mode::own;
  if (remote) {
    if (eighths)
      c = fraction(c, eighths, small, a.num("gang"), a.num("unit"));
    c = copies(c);
  }
  auto r = run(o, routes, timing, trace);
  const double window = double(r.window) / 1e9;
  const U boards = o.mode == Mode::own ? o.hosts / o.share : U(remote);
  const double units =
      double(boards) * (eighths ? 8 * double(eighths) / double(a.num("unit"))
                                : 8 * double(c.stacks));
  const double rate = units / 8 * window;
  if (a.pick("head", {"0", "1"}))
    std::cout << "mode,hosts,cohorts,share,dispatch,shape,rate,eighths,groups,"
                 "tokens,tok_s,active,busiest,p50_ns,p90_ns,p99_ns,p999_ns,"
                 "arrived,finished,running,waiting,queued,worst_wait_ns,peak,"
                 "offered_tok_s,mac_util,media_util,read_gbs,wire_gbs,late,"
                 "distinct\n";
  auto per = [](double x, double y) { return y > 0 ? x / y : 0; };
  std::cout << a.v["mode"] << ',' << o.hosts << ',' << o.cohorts << ','
            << o.share << ',' << a.v["dispatch"] << ',' << a.v["shape"] << ','
            << o.rate << ',' << units << ',' << (remote ? c.groups : 0) << ','
            << r.tokens << ',' << double(r.tokens) / window << ',' << r.active
            << ',' << r.busiest << ',' << r.percentile(.5) << ','
            << r.percentile(.9) << ',' << r.percentile(.99) << ','
            << r.percentile(.999) << ',' << r.arrived << ',' << r.finished
            << ',' << r.running << ',' << r.waiting << ',' << r.queued << ','
            << r.worst_wait << ',' << r.peak << ','
            << (o.span ? double(r.offered) / (double(o.span) / 1e9) : 0) << ','
            << per(double(r.ops), rate * double(full.ops)) << ','
            << per(double(r.bytes), rate * double(full.bandwidth())) << ','
            << double(r.bytes) / window / 1e9 << ','
            << double(r.wire) / window / 1e9 << ','
            << per(double(r.late), double(r.commands)) << ','
            << per(double(r.unique), double(r.commands)) << '\n';
  return 0;
}

int main(int argc, char **argv) {
  try {
    return go(argc, argv);
  } catch (const std::invalid_argument &e) {
    std::cerr << "invalid input: " << e.what() << '\n';
    return 2;
  } catch (const std::exception &e) {
    std::cerr << "error: " << e.what() << '\n';
    return 1;
  }
}
