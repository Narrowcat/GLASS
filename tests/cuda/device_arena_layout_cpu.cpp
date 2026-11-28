#include "wbpp_device_arena_layout.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>

int main(){
  constexpr std::size_t capacity=256*128;WbppDeviceArenaLayout arena(capacity);
  struct Block{std::size_t offset,units;};std::vector<Block> blocks;std::mt19937 random(195312);
  std::size_t checks=0;
  for(int turn=0;turn<20000;++turn){
    if(!blocks.empty()&&(random()%3==0)){
      auto index=random()%blocks.size();arena.release(blocks[index].offset);blocks.erase(blocks.begin()+index);
    }else{
      const auto bytes=1+random()%4096,units=(bytes+255)/256*256;
      try{
        const auto offset=arena.acquire(bytes);assert(offset%256==0&&offset+units<=capacity);
        for(auto block:blocks)assert(offset+units<=block.offset||block.offset+block.units<=offset);
        blocks.push_back({offset,units});
      }catch(const std::bad_alloc&){
        auto sorted=blocks;std::sort(sorted.begin(),sorted.end(),[](Block a,Block b){return a.offset<b.offset;});
        std::size_t previous=0;for(auto block:sorted){assert(block.offset-previous<units);previous=block.offset+block.units;}
        assert(capacity-previous<units);
      }
    }
    std::size_t used=0;for(auto block:blocks)used+=block.units;
    assert(arena.used()==used&&used<=capacity&&arena.peak()<=capacity);++checks;
    auto sorted=blocks;std::sort(sorted.begin(),sorted.end(),[](Block a,Block b){return a.offset<b.offset;});
    std::size_t end=0,largest=0;
    for(auto block:sorted){largest=std::max(largest,block.offset-end);end=block.offset+block.units;}
    largest=std::max(largest,capacity-end);assert(arena.largest_free()==largest);
  }
  for(auto block:blocks)arena.release(block.offset);
  assert(arena.used()==0);const auto all=arena.acquire(capacity);assert(all==0);
  try{arena.acquire(1);assert(false);}catch(const std::bad_alloc&){}
  arena.release(all);try{arena.release(all);assert(false);}catch(const std::logic_error&){}
  printf("{\"status\":\"passed\",\"randomized_operations\":%zu,\"full_capacity_recoalesced\":true,\"GPU_executed\":false}\n",checks);
}
