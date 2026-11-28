#pragma once
#include <cstddef>
#include <cstdio>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <stdexcept>

class WbppDeviceArenaExhausted:public std::bad_alloc {
  char message_[192]{};
public:
  WbppDeviceArenaExhausted(std::size_t requested,std::size_t available,std::size_t largest)noexcept{
    std::snprintf(message_,sizeof(message_),"fixed_gpu_arena_exhausted: requested=%zu available=%zu largest=%zu",requested,available,largest);
  }
  const char* what()const noexcept override{return message_;}
};

// Pure host bookkeeping for a fixed GPU slab. A block must have completed all
// GPU consumers before release(); this class never treats a queued free as ready.
class WbppDeviceArenaLayout {
public:
  static constexpr std::size_t alignment = 256;
  explicit WbppDeviceArenaLayout(std::size_t capacity):capacity_(capacity){
    if(!capacity || capacity%alignment)throw std::invalid_argument("arena capacity must be a positive multiple of 256");
    free_.emplace(0,capacity);
  }
  std::size_t acquire(std::size_t bytes){
    if(!bytes || bytes>std::numeric_limits<std::size_t>::max()-alignment+1)throw std::bad_alloc();
    bytes=(bytes+alignment-1)/alignment*alignment;
    std::lock_guard<std::mutex> lock(mutex_);
    auto best=free_.end();
    for(auto i=free_.begin();i!=free_.end();++i)
      if(i->second>=bytes && (best==free_.end()||i->second<best->second))best=i;
    if(best==free_.end()){
      std::size_t largest=0;for(const auto& block:free_)if(block.second>largest)largest=block.second;
      throw WbppDeviceArenaExhausted(bytes,capacity_-used_,largest);
    }
    const auto offset=best->first,remaining=best->second-bytes;
    // Allocate metadata first. A host bad_alloc must not lose a free interval.
    active_.emplace(offset,bytes);
    if(remaining){try{free_.emplace(offset+bytes,remaining);}catch(...){active_.erase(offset);throw;}}
    free_.erase(best);used_+=bytes;if(used_>peak_)peak_=used_;
    return offset;
  }
  void release(std::size_t offset){
    std::lock_guard<std::mutex> lock(mutex_);
    auto active=active_.find(offset);
    if(active==active_.end())throw std::logic_error("arena block owner mismatch");
    const auto bytes=active->second;
    auto next=free_.lower_bound(offset);std::size_t start=offset,length=bytes;
    auto previous=next;
    if(previous!=free_.begin())--previous;
    const bool left=next!=free_.begin() && previous->first+previous->second==offset;
    const bool right=next!=free_.end() && offset+bytes==next->first;
    if(left){start=previous->first;length+=previous->second;}
    if(right)length+=next->second;
    if(left)previous->second=length;
    else free_.emplace(start,length); // No mutation before possible host allocation failure.
    if(right)free_.erase(next);
    active_.erase(active);used_-=bytes;
  }
  std::size_t used()const{std::lock_guard<std::mutex> lock(mutex_);return used_;}
  std::size_t peak()const{std::lock_guard<std::mutex> lock(mutex_);return peak_;}
  std::size_t capacity()const{return capacity_;}
  std::size_t largest_free()const{
    std::lock_guard<std::mutex> lock(mutex_);std::size_t largest=0;
    for(const auto& block:free_)if(block.second>largest)largest=block.second;
    return largest;
  }
private:
  std::size_t capacity_,used_=0,peak_=0;
  mutable std::mutex mutex_;
  std::map<std::size_t,std::size_t> free_,active_;
};
